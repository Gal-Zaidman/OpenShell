// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The native-network enforcer's side of sandbox configuration.
//!
//! In native-network mode a host enforcer applies each sandbox's network
//! policy outside the workload. The gateway holds workload activation until
//! the enforcer accepts the sandbox's current runtime generation, and a policy
//! revision becomes current only once both the supervisor and the enforcer
//! have accepted it.

use super::{
    acquire_policy_guard, advance_and_supersede, bounded_configuration_diagnostic,
    build_base_sandbox_config_snapshot, build_provider_environment_snapshot,
    configuration_generation_matches, is_configuration_rejection, provider_environment_response,
    sandbox_config_response, unadmitted_sandbox_config,
};
use crate::ServerState;
use crate::auth::principal::Principal;
use crate::persistence::PolicyRecord;
use crate::policy_store::PolicyStoreExt;
use openshell_core::ObjectId;
use openshell_core::proto::{
    ConfigurationAdmissionState, GetSandboxConfigRequest, GetSandboxConfigResponse,
    GetSandboxProviderEnvironmentRequest, GetSandboxProviderEnvironmentResponse,
    ProviderEnvironmentValueClassification, ReportSandboxConfigurationRequest, Sandbox,
    SandboxConfigSnapshot, SandboxConfigurationAdmission,
};
use openshell_supervisor_control::HostRole;
use std::sync::Arc;
use tonic::{Request, Status};
use tracing::info;

/// Prefix of a policy revision's load error written for an enforcer rejection.
/// It keeps a later supervisor load result from marking the revision loaded.
/// The row keeps `loaded_at_ms`, which records whether the supervisor loaded
/// the revision.
pub(super) const ENFORCER_LOAD_ERROR_PREFIX: &str = "enforcer: ";

pub(super) fn is_enforcer<T>(request: &Request<T>) -> bool {
    matches!(
        request.extensions().get::<Principal>(),
        Some(Principal::Supervisor(host)) if host.identity.role == HostRole::Enforcer
    )
}

fn check_enforcer_request(state: &ServerState, sandbox_id: &str) -> Result<(), Status> {
    if state.compute.native_network().is_none() {
        return Err(Status::permission_denied(
            "the gateway does not run in native-network mode",
        ));
    }
    if sandbox_id.is_empty() {
        return Err(Status::invalid_argument("sandbox_id is required"));
    }
    Ok(())
}

/// Resolve the sandbox an enforcer request names by ID. The enforcer reaches
/// only sandboxes created in native-network mode that have a runtime
/// generation, never a stock sandbox left from before the mode was enabled.
async fn enforcer_sandbox(state: &ServerState, sandbox_id: &str) -> Result<Sandbox, Status> {
    check_enforcer_request(state, sandbox_id)?;
    let sandbox = state
        .store
        .get_message::<Sandbox>(sandbox_id)
        .await
        .map_err(|error| Status::internal(format!("fetch sandbox failed: {error}")))?
        .ok_or_else(|| Status::not_found("sandbox not found"))?;
    if sandbox
        .status
        .as_ref()
        .and_then(|status| status.enforcer_admission.as_ref())
        .is_none()
    {
        return Err(Status::permission_denied(
            "the sandbox was not created in native-network mode",
        ));
    }
    crate::compute::sandbox_runtime_generation(&sandbox).map_err(Status::failed_precondition)?;
    Ok(sandbox)
}

/// The enforcer's accepted `provider_env_revision` for the sandbox's current
/// runtime generation, or 0.
fn accepted_provider_env_revision(sandbox: &Sandbox) -> u64 {
    crate::compute::accepted_enforcer_admission(sandbox)
        .map_or(0, |admission| admission.provider_env_revision)
}

/// The configuration the enforcer judges: the base snapshot, unaffected by the
/// activation hold, with the runtime generation the enforcer reports against.
pub(super) async fn sandbox_config(
    state: &Arc<ServerState>,
    request: &GetSandboxConfigRequest,
) -> Result<GetSandboxConfigResponse, Status> {
    if !request.name.is_empty() || request.workspace_scope.is_some() {
        return Err(Status::invalid_argument(
            "the enforcer selects a sandbox by sandbox_id only; leave name and workspace_scope empty",
        ));
    }
    let sandbox = enforcer_sandbox(state, &request.sandbox_id).await?;
    let generation = crate::compute::sandbox_runtime_generation(&sandbox)
        .map_err(Status::failed_precondition)?;
    let mut snapshot = match build_base_sandbox_config_snapshot(state, &sandbox).await {
        Ok(snapshot) => snapshot,
        Err(error) if is_configuration_rejection(&error) => {
            unadmitted_sandbox_config(state, &sandbox, &error)
        }
        Err(error) => return Err(error),
    };
    super::require_policy_capabilities(
        request.supported_capabilities.clone(),
        snapshot.policy.as_ref(),
    )?;
    snapshot.configuration_instance_id = generation.as_str().to_string();
    snapshot.enforcer_provider_env_revision = accepted_provider_env_revision(&sandbox);
    Ok(sandbox_config_response(snapshot))
}

/// The sandbox's provider environment with the placeholder the workload
/// receives for each static credential, so the enforcer can substitute it.
pub(super) async fn provider_environment(
    state: &Arc<ServerState>,
    request: &GetSandboxProviderEnvironmentRequest,
) -> Result<GetSandboxProviderEnvironmentResponse, Status> {
    let sandbox = enforcer_sandbox(state, &request.sandbox_id).await?;
    if !request.supports_static_credential_bindings
        || !request.supports_stable_placeholder_environment_keys
    {
        return Err(Status::invalid_argument(
            "the enforcer must support static credential bindings and stable placeholder keys",
        ));
    }
    let mut snapshot = build_provider_environment_snapshot(
        state,
        &sandbox,
        request.supports_static_credential_bindings,
        request.supports_stable_placeholder_environment_keys,
    )
    .await?;
    let revision = snapshot.provider_env_revision;
    for value in &mut snapshot.values {
        if value.classification
            != i32::from(ProviderEnvironmentValueClassification::StaticCredential)
        {
            continue;
        }
        let handle = value
            .static_credential_binding
            .as_ref()
            .map(|binding| binding.workload_credential_handle.as_str())
            .filter(|_| value.stable_placeholder);
        value.workload_placeholder =
            openshell_core::secrets::workload_placeholder(&value.name, revision, handle);
    }
    Ok(provider_environment_response(snapshot))
}

/// Hold a sandbox's first activation until the enforcer accepts its current
/// runtime generation. Once the supervisor has accepted a configuration, the
/// workload runs and later updates reach both sides without a hold.
pub(super) fn apply_enforcer_hold(
    state: &ServerState,
    snapshot: &mut SandboxConfigSnapshot,
    sandbox: &Sandbox,
) {
    if state.compute.native_network().is_none() {
        return;
    }
    snapshot.enforcer_provider_env_revision = accepted_provider_env_revision(sandbox);
    let status = sandbox.status.as_ref();
    let supervisor_accepted = status
        .and_then(|status| status.configuration_admission.as_ref())
        .is_some_and(|admission| {
            admission.state == i32::from(ConfigurationAdmissionState::Accepted)
        });
    if !snapshot.configuration_admitted
        || supervisor_accepted
        || crate::compute::accepted_enforcer_admission(sandbox).is_some()
    {
        return;
    }
    let rejection = crate::compute::current_enforcer_admission(sandbox).filter(|admission| {
        admission.state == i32::from(ConfigurationAdmissionState::Rejected)
            && admission.policy_hash == snapshot.policy_hash
            && admission.provider_env_revision == snapshot.provider_env_revision
    });
    snapshot.configuration_admitted = false;
    if let Some(rejection) = rejection {
        snapshot.configuration_error = crate::compute::enforcer_rejection_message(&rejection.error);
    } else {
        snapshot.activation_pending = true;
        snapshot.configuration_error = crate::compute::ENFORCER_PENDING_MESSAGE.to_string();
    }
}

/// Policy revision `version` when the enforcer rejected it. The caller holds
/// the sandbox's mutation guard.
pub(super) async fn rejected_revision(
    state: &ServerState,
    sandbox_id: &str,
    version: u32,
) -> Result<Option<PolicyRecord>, Status> {
    Ok(fetch_revision(state, sandbox_id, version)
        .await?
        .filter(is_enforcer_failure))
}

async fn fetch_revision(
    state: &ServerState,
    sandbox_id: &str,
    version: u32,
) -> Result<Option<PolicyRecord>, Status> {
    state
        .store
        .get_policy_by_version(sandbox_id, i64::from(version))
        .await
        .map_err(|error| Status::internal(format!("fetch policy revision failed: {error}")))
}

async fn set_revision_status(
    state: &ServerState,
    record: &PolicyRecord,
    status: &str,
    load_error: Option<&str>,
) -> Result<(), Status> {
    state
        .store
        .update_policy_status(
            &record.sandbox_id,
            record.version,
            status,
            load_error,
            record.loaded_at_ms,
        )
        .await
        .map(|_| ())
        .map_err(|error| Status::internal(format!("update policy status failed: {error}")))
}

fn is_enforcer_failure(record: &PolicyRecord) -> bool {
    record.status == "failed"
        && record
            .load_error
            .as_deref()
            .is_some_and(|error| error.starts_with(ENFORCER_LOAD_ERROR_PREFIX))
}

/// Record the enforcer's verdict on a sandbox's configuration.
pub(super) async fn report_configuration(
    state: &Arc<ServerState>,
    request: ReportSandboxConfigurationRequest,
) -> Result<(), Status> {
    let sandbox_id = request.sandbox_id;
    let mut admission = request
        .admission
        .ok_or_else(|| Status::invalid_argument("admission is required"))?;
    let reported = ConfigurationAdmissionState::try_from(admission.state)
        .map_err(|_| Status::invalid_argument("invalid admission state"))?;
    if !matches!(
        reported,
        ConfigurationAdmissionState::Accepted | ConfigurationAdmissionState::Rejected
    ) {
        return Err(Status::invalid_argument(
            "the enforcer reports ACCEPTED or REJECTED",
        ));
    }
    check_enforcer_request(state, &sandbox_id)?;
    let _guard = acquire_policy_guard(state, &sandbox_id).await?;
    let mut sandbox = enforcer_sandbox(state, &sandbox_id).await?;
    check_report_generation(&sandbox, &admission)?;
    // A verdict on a configuration that has since changed is stale either way.
    let snapshot = build_base_sandbox_config_snapshot(state, &sandbox)
        .await
        .map_err(|error| {
            if is_configuration_rejection(&error) {
                Status::aborted("configuration is not admitted; fetch and validate again")
            } else {
                error
            }
        })?;
    let config = sandbox_config_response(snapshot);
    // While the enforcer holds back a policy update, it may still accept the
    // current provider revision under the policy it already enforces, so
    // credential rotation doesn't wait on an unrelated policy fix.
    let accepted_policy = crate::compute::accepted_enforcer_admission(&sandbox)
        .filter(|accepted| same_policy(accepted, &admission))
        .cloned();
    let rotation = accepted_policy
        .filter(|_| reported == ConfigurationAdmissionState::Accepted)
        .filter(|_| admission.provider_env_revision == config.provider_env_revision)
        .filter(|accepted| accepted.provider_env_revision != admission.provider_env_revision);
    if !config.configuration_admitted
        || (rotation.is_none() && !configuration_generation_matches(&admission, &config))
    {
        return Err(Status::aborted(
            "configuration changed or is not admitted; fetch and validate again",
        ));
    }
    if reported == ConfigurationAdmissionState::Accepted {
        admission.error.clear();
    } else {
        admission.error = bounded_configuration_diagnostic(&admission.error)
            .trim()
            .to_string();
        if admission.error.is_empty() {
            admission.error = "no reason given".to_string();
        }
    }
    // A rejection of the configuration the enforcer already accepted comes
    // from a replica that lost the sandbox; the accepting replica enforces it.
    if reported == ConfigurationAdmissionState::Rejected
        && crate::compute::accepted_enforcer_admission(&sandbox)
            .is_some_and(|accepted| same_configuration(accepted, &admission))
    {
        return Ok(());
    }
    // The guard excludes every configuration writer, but driver status
    // writes still race the slow snapshot build above.
    let mut attempts = 0;
    let updated = loop {
        // A rejected update does not undo the configuration the enforcer
        // already applies.
        let stored_admission = match crate::compute::accepted_enforcer_admission(&sandbox) {
            Some(current) if rotation.is_some() => {
                if !same_policy(current, &admission) {
                    return Err(Status::aborted(
                        "configuration changed; fetch and validate again",
                    ));
                }
                SandboxConfigurationAdmission {
                    provider_env_revision: admission.provider_env_revision,
                    ..current.clone()
                }
            }
            None if rotation.is_some() => {
                return Err(Status::aborted(
                    "configuration changed; fetch and validate again",
                ));
            }
            Some(current) if reported == ConfigurationAdmissionState::Rejected => {
                SandboxConfigurationAdmission {
                    error: admission.error.clone(),
                    ..current.clone()
                }
            }
            _ => admission.clone(),
        };
        let expected_version = sandbox
            .metadata
            .as_ref()
            .map_or(0, |metadata| metadata.resource_version);
        match state
            .store
            .update_message_cas::<Sandbox, _>(&sandbox_id, expected_version, |sandbox| {
                sandbox
                    .status
                    .get_or_insert_with(Default::default)
                    .enforcer_admission = Some(stored_admission.clone());
                crate::compute::apply_configuration_readiness(sandbox);
            })
            .await
        {
            Ok(updated) => break updated,
            Err(crate::persistence::PersistenceError::Conflict { .. }) if attempts < 3 => {
                attempts += 1;
                sandbox = enforcer_sandbox(state, &sandbox_id).await?;
                check_report_generation(&sandbox, &admission)?;
            }
            Err(error) => {
                return Err(super::super::persistence_error_to_status(
                    error,
                    "report enforcer admission",
                ));
            }
        }
    };
    state.sandbox_index.update_from_sandbox(&updated);
    state.sandbox_watch_bus.notify(&sandbox_id);
    if rotation.is_some() {
        return Ok(());
    }
    match reported {
        ConfigurationAdmissionState::Accepted => {
            record_accepted_revision(state, &updated, admission.policy_version).await
        }
        _ => record_rejected_revision(state, &updated, &admission).await,
    }
}

fn check_report_generation(
    sandbox: &Sandbox,
    admission: &SandboxConfigurationAdmission,
) -> Result<(), Status> {
    let generation =
        crate::compute::sandbox_runtime_generation(sandbox).map_err(Status::failed_precondition)?;
    if admission.instance_id != generation.as_str() {
        return Err(Status::failed_precondition(
            "sandbox runtime generation has changed",
        ));
    }
    Ok(())
}

fn same_policy(
    left: &SandboxConfigurationAdmission,
    right: &SandboxConfigurationAdmission,
) -> bool {
    (
        &left.instance_id,
        left.policy_version,
        &left.policy_hash,
        left.config_revision,
    ) == (
        &right.instance_id,
        right.policy_version,
        &right.policy_hash,
        right.config_revision,
    )
}

fn same_configuration(
    left: &SandboxConfigurationAdmission,
    right: &SandboxConfigurationAdmission,
) -> bool {
    (
        &left.instance_id,
        left.policy_version,
        &left.policy_hash,
        left.config_revision,
        left.provider_env_revision,
    ) == (
        &right.instance_id,
        right.policy_version,
        &right.policy_hash,
        right.config_revision,
        right.provider_env_revision,
    )
}

/// Mark the rejected revision failed so `policy --wait` reports the
/// enforcer's rejection. The current revision stays active on both sides.
/// The admission names the revision by version: its hash is of the effective
/// policy, which differs from the revision's once providers add rules. A
/// revision the supervisor failed keeps the supervisor's error. A revision the
/// enforcer has accepted stays accepted: a late rejection, such as one from a
/// replica that lost the sandbox, must not fail it.
async fn record_rejected_revision(
    state: &ServerState,
    sandbox: &Sandbox,
    admission: &SandboxConfigurationAdmission,
) -> Result<(), Status> {
    let accepted_version = crate::compute::accepted_enforcer_admission(sandbox)
        .map_or(0, |accepted| accepted.policy_version);
    if admission.policy_version <= sandbox.current_policy_version()
        || admission.policy_version <= accepted_version
    {
        return Ok(());
    }
    let Some(rejected) =
        fetch_revision(state, sandbox.object_id(), admission.policy_version).await?
    else {
        return Ok(());
    };
    if !matches!(rejected.status.as_str(), "pending" | "loaded") && !is_enforcer_failure(&rejected)
    {
        return Ok(());
    }
    let load_error = format!("{ENFORCER_LOAD_ERROR_PREFIX}{}", admission.error);
    set_revision_status(state, &rejected, "failed", Some(&load_error)).await?;
    info!(
        sandbox_id = sandbox.object_id(),
        version = rejected.version,
        "the network enforcer rejected a policy revision"
    );
    Ok(())
}

/// Advance the current policy version to the accepted revision when the
/// supervisor has loaded it too. A revision a prior enforcer rejection failed
/// returns to the status the supervisor's result gives it.
async fn record_accepted_revision(
    state: &Arc<ServerState>,
    sandbox: &Sandbox,
    version: u32,
) -> Result<(), Status> {
    let Some(record) = fetch_revision(state, sandbox.object_id(), version).await? else {
        return Ok(());
    };
    let loaded = if is_enforcer_failure(&record) {
        let loaded = record.loaded_at_ms.is_some();
        set_revision_status(
            state,
            &record,
            if loaded { "loaded" } else { "pending" },
            None,
        )
        .await?;
        loaded
    } else {
        record.status == "loaded"
    };
    if loaded {
        advance_and_supersede(state, sandbox.object_id(), version).await?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::tests::{test_provider, test_sandbox, with_sandbox};
    use super::super::{
        deterministic_policy_hash, handle_get_sandbox_config, handle_get_sandbox_policy_status,
        handle_get_sandbox_provider_environment, handle_report_policy_status,
        handle_report_sandbox_configuration,
    };
    use crate::auth::principal::{Principal, SupervisorPrincipal};
    use crate::grpc::test_support::{authed_request, test_native_network_server_state};
    use crate::policy_store::PolicyStoreExt;
    use openshell_core::proto::{
        ConfigurationAdmissionState as Admission, GetSandboxConfigRequest,
        GetSandboxConfigResponse, GetSandboxPolicyStatusRequest,
        GetSandboxProviderEnvironmentRequest, NetworkMiddlewareConfig, PolicyStatus,
        ReportPolicyStatusRequest, ReportSandboxConfigurationRequest, Sandbox,
        SandboxConfigurationAdmission,
    };
    use openshell_core::sandbox_generation::SandboxGenerationId;
    use openshell_supervisor_control::{HostIdentity, HostRole};
    use prost::Message;
    use std::sync::Arc;
    use tonic::{Code, Request};

    const SANDBOX_ID: &str = "sb-enforced";

    fn as_enforcer<T>(mut request: Request<T>) -> Request<T> {
        request
            .extensions_mut()
            .insert(Principal::Supervisor(SupervisorPrincipal {
                identity: HostIdentity {
                    subject: "openshell-enforcer:test".to_string(),
                    token_id: "token".to_string(),
                    expires_at: i64::MAX,
                    node: None,
                    role: HostRole::Enforcer,
                },
            }));
        request
    }

    /// A native-network sandbox whose supervisor registered, with policy
    /// revision 1 stored.
    async fn enforced_sandbox() -> (Arc<crate::ServerState>, String) {
        enforced_sandbox_with(openshell_policy::restrictive_default_policy(), Vec::new()).await
    }

    async fn enforced_sandbox_with(
        policy: openshell_core::proto::SandboxPolicy,
        providers: Vec<String>,
    ) -> (Arc<crate::ServerState>, String) {
        let state = test_native_network_server_state().await;
        let mut sandbox = test_sandbox(SANDBOX_ID, "enforced", policy.clone(), providers);
        let generation = SandboxGenerationId::from_start_resource_version(7);
        sandbox.metadata.as_mut().unwrap().annotations.insert(
            crate::auth::sandbox_session::RUNTIME_GENERATION_ANNOTATION.to_string(),
            generation.as_str().to_string(),
        );
        let status = sandbox.status.get_or_insert_with(Default::default);
        status.configuration_admission = Some(SandboxConfigurationAdmission {
            instance_id: uuid::Uuid::new_v4().to_string(),
            state: Admission::Pending.into(),
            ..Default::default()
        });
        status.enforcer_admission = Some(SandboxConfigurationAdmission {
            state: Admission::Pending.into(),
            ..Default::default()
        });
        state.store.put_message(&sandbox).await.unwrap();
        put_revision(&state, 1, &policy).await;
        (state, generation.into_string())
    }

    async fn put_revision(
        state: &crate::ServerState,
        version: i64,
        policy: &openshell_core::proto::SandboxPolicy,
    ) {
        state
            .store
            .put_policy_revision(
                &format!("{SANDBOX_ID}-v{version}"),
                SANDBOX_ID,
                "default",
                version,
                &policy.encode_to_vec(),
                &deterministic_policy_hash(policy),
            )
            .await
            .unwrap();
    }

    async fn supervisor_config(state: &Arc<crate::ServerState>) -> GetSandboxConfigResponse {
        handle_get_sandbox_config(
            state,
            with_sandbox(
                Request::new(GetSandboxConfigRequest {
                    name: "enforced".to_string(),
                    ..Default::default()
                }),
                SANDBOX_ID,
            ),
        )
        .await
        .unwrap()
        .into_inner()
    }

    async fn enforcer_config(state: &Arc<crate::ServerState>) -> GetSandboxConfigResponse {
        handle_get_sandbox_config(
            state,
            as_enforcer(Request::new(GetSandboxConfigRequest {
                sandbox_id: SANDBOX_ID.to_string(),
                ..Default::default()
            })),
        )
        .await
        .unwrap()
        .into_inner()
    }

    async fn enforcer_report(
        state: &Arc<crate::ServerState>,
        admission: SandboxConfigurationAdmission,
    ) -> Result<(), tonic::Status> {
        handle_report_sandbox_configuration(
            state,
            as_enforcer(Request::new(ReportSandboxConfigurationRequest {
                sandbox_id: SANDBOX_ID.to_string(),
                admission: Some(admission),
                expected_instance_id: String::new(),
            })),
        )
        .await
        .map(|_| ())
    }

    fn verdict(
        config: &GetSandboxConfigResponse,
        state: Admission,
    ) -> SandboxConfigurationAdmission {
        SandboxConfigurationAdmission {
            instance_id: config.configuration_instance_id.clone(),
            state: state.into(),
            policy_version: config.version,
            policy_hash: config.policy_hash.clone(),
            config_revision: config.config_revision,
            provider_env_revision: config.provider_env_revision,
            error: String::new(),
        }
    }

    async fn stored(state: &crate::ServerState) -> Sandbox {
        state
            .store
            .get_message::<Sandbox>(SANDBOX_ID)
            .await
            .unwrap()
            .unwrap()
    }

    fn ready_reason(sandbox: &Sandbox) -> String {
        sandbox
            .status
            .as_ref()
            .unwrap()
            .conditions
            .iter()
            .find(|condition| condition.r#type == "ConfigurationReady")
            .map(|condition| condition.reason.clone())
            .unwrap_or_default()
    }

    #[tokio::test]
    async fn activation_waits_for_the_enforcer_to_accept_the_generation() {
        let (state, generation) = enforced_sandbox().await;
        let mut sandbox = stored(&state).await;
        crate::compute::apply_configuration_readiness(&mut sandbox);
        assert_eq!(ready_reason(&sandbox), crate::compute::ENFORCER_PENDING);

        let held = supervisor_config(&state).await;
        assert!(!held.configuration_admitted);
        assert!(held.activation_pending);

        let judged = enforcer_config(&state).await;
        assert!(
            judged.configuration_admitted,
            "the enforcer reads the base snapshot"
        );
        assert!(!judged.activation_pending);
        assert_eq!(judged.configuration_instance_id, generation);

        let mut rejected = verdict(&judged, Admission::Rejected);
        rejected.error = "VF unavailable\non node".to_string();
        enforcer_report(&state, rejected).await.unwrap();
        let refused = supervisor_config(&state).await;
        assert!(!refused.configuration_admitted);
        assert!(!refused.activation_pending, "a rejection is not a wait");
        assert_eq!(
            refused.configuration_error,
            "The network enforcer rejected the configuration: VF unavailable on node"
        );
        assert_eq!(
            ready_reason(&stored(&state).await),
            crate::compute::ENFORCER_REJECTED
        );
        let mut echoed = stored(&state).await;
        let status = echoed.status.as_mut().unwrap();
        let supervisor = status.configuration_admission.as_mut().unwrap();
        supervisor.state = Admission::Rejected.into();
        supervisor.error.clone_from(&refused.configuration_error);
        crate::compute::apply_configuration_readiness(&mut echoed);
        assert_eq!(
            ready_reason(&echoed),
            crate::compute::ENFORCER_REJECTED,
            "the supervisor's echo of the rejection keeps the enforcer as its source"
        );
        echoed
            .status
            .as_mut()
            .unwrap()
            .configuration_admission
            .as_mut()
            .unwrap()
            .error = "invalid policy".to_string();
        crate::compute::apply_configuration_readiness(&mut echoed);
        assert_eq!(ready_reason(&echoed), "ConfigurationInvalid");

        let mut old_generation = verdict(&judged, Admission::Accepted);
        old_generation.instance_id =
            SandboxGenerationId::from_start_resource_version(3).into_string();
        assert_eq!(
            enforcer_report(&state, old_generation)
                .await
                .unwrap_err()
                .code(),
            Code::FailedPrecondition
        );
        let mut outdated = verdict(&judged, Admission::Accepted);
        outdated.policy_hash = "outdated".to_string();
        assert_eq!(
            enforcer_report(&state, outdated).await.unwrap_err().code(),
            Code::Aborted
        );

        enforcer_report(&state, verdict(&judged, Admission::Accepted))
            .await
            .unwrap();
        let released = supervisor_config(&state).await;
        assert!(released.configuration_admitted);
        assert!(!released.activation_pending);
        assert_eq!(
            released.enforcer_provider_env_revision,
            judged.provider_env_revision
        );
    }

    #[tokio::test]
    async fn readiness_ignores_a_previous_generations_rejection() {
        let (state, _) = enforced_sandbox().await;
        let mut rejected = verdict(&enforcer_config(&state).await, Admission::Rejected);
        rejected.error = "VF unavailable".to_string();
        enforcer_report(&state, rejected).await.unwrap();
        let mut sandbox = stored(&state).await;
        sandbox.metadata.as_mut().unwrap().annotations.insert(
            crate::auth::sandbox_session::RUNTIME_GENERATION_ANNOTATION.to_string(),
            SandboxGenerationId::from_start_resource_version(9).into_string(),
        );
        crate::compute::apply_configuration_readiness(&mut sandbox);
        let condition = sandbox
            .status
            .as_ref()
            .unwrap()
            .conditions
            .iter()
            .find(|condition| condition.r#type == "ConfigurationReady")
            .unwrap();
        assert_eq!(condition.reason, crate::compute::ENFORCER_PENDING);
        assert_eq!(condition.message, crate::compute::ENFORCER_PENDING_MESSAGE);
    }

    #[cfg(feature = "experimental")]
    #[tokio::test]
    async fn a_cedar_policy_needs_an_enforcer_with_cedar_support() {
        let cedar_policy = openshell_core::proto::SandboxPolicy {
            version: 1,
            cedar_policy: Some(openshell_core::proto::CedarPolicy {
                source: "permit(principal, \
                action == Sandbox::Action::\"NetworkConnect\", \
                resource == Sandbox::NetworkEndpoint::\"api.github.com:443\");"
                    .to_string(),
            }),
            ..Default::default()
        };
        let (state, _) = enforced_sandbox_with(cedar_policy, Vec::new()).await;
        let request = |supported_capabilities: Vec<String>| {
            as_enforcer(Request::new(GetSandboxConfigRequest {
                sandbox_id: SANDBOX_ID.to_string(),
                supported_capabilities,
                ..Default::default()
            }))
        };
        let error = handle_get_sandbox_config(&state, request(Vec::new()))
            .await
            .unwrap_err();
        assert_eq!(error.code(), Code::Unimplemented);
        let config = handle_get_sandbox_config(
            &state,
            request(vec![
                openshell_core::extension_protocol::POLICY_CEDAR_V1.to_string(),
            ]),
        )
        .await
        .unwrap()
        .into_inner();
        assert!(
            config
                .policy
                .is_some_and(|policy| policy.cedar_policy.is_some())
        );
    }

    #[tokio::test]
    async fn only_the_enforcer_selects_a_sandbox_by_id() {
        let (state, _) = enforced_sandbox().await;
        let error = handle_get_sandbox_config(
            &state,
            with_sandbox(
                Request::new(GetSandboxConfigRequest {
                    sandbox_id: SANDBOX_ID.to_string(),
                    name: "enforced".to_string(),
                    ..Default::default()
                }),
                SANDBOX_ID,
            ),
        )
        .await
        .unwrap_err();
        assert_eq!(error.code(), Code::InvalidArgument);

        let error = handle_get_sandbox_config(
            &state,
            as_enforcer(Request::new(GetSandboxConfigRequest::default())),
        )
        .await
        .unwrap_err();
        assert_eq!(error.code(), Code::InvalidArgument);
        for request in [
            GetSandboxConfigRequest {
                sandbox_id: SANDBOX_ID.to_string(),
                name: "enforced".to_string(),
                ..Default::default()
            },
            GetSandboxConfigRequest {
                sandbox_id: SANDBOX_ID.to_string(),
                workspace_scope: Some(
                    openshell_core::proto::datamodel::v1::WorkspaceSelector::default(),
                ),
                ..Default::default()
            },
        ] {
            let error = handle_get_sandbox_config(&state, as_enforcer(Request::new(request)))
                .await
                .unwrap_err();
            assert_eq!(error.code(), Code::InvalidArgument);
        }

        let judged = enforcer_config(&state).await;
        assert_eq!(
            enforcer_report(&state, verdict(&judged, Admission::Pending))
                .await
                .unwrap_err()
                .code(),
            Code::InvalidArgument
        );
    }

    async fn supervisor_loaded(state: &Arc<crate::ServerState>, version: u32) {
        handle_report_policy_status(
            state,
            with_sandbox(
                Request::new(ReportPolicyStatusRequest {
                    sandbox_id: SANDBOX_ID.to_string(),
                    version,
                    status: PolicyStatus::Loaded as i32,
                    load_error: String::new(),
                }),
                SANDBOX_ID,
            ),
        )
        .await
        .unwrap();
    }

    async fn policy_status(state: &Arc<crate::ServerState>, version: u32) -> (PolicyStatus, u32) {
        let response = handle_get_sandbox_policy_status(
            state,
            authed_request(GetSandboxPolicyStatusRequest {
                sandbox: "enforced".to_string(),
                version,
                workspace_scope: Some(openshell_core::proto::workspace_selector(
                    "default".to_string(),
                )),
                ..Default::default()
            }),
        )
        .await
        .unwrap()
        .into_inner();
        let revision = response.revision.unwrap();
        (
            PolicyStatus::try_from(revision.status).unwrap(),
            response.active_version,
        )
    }

    #[tokio::test]
    async fn a_revision_is_current_once_both_sides_accept_it() {
        let (state, _) = enforced_sandbox().await;
        enforcer_report(
            &state,
            verdict(&enforcer_config(&state).await, Admission::Accepted),
        )
        .await
        .unwrap();
        supervisor_loaded(&state, 1).await;
        assert_eq!(policy_status(&state, 1).await, (PolicyStatus::Loaded, 1));

        let mut update = openshell_policy::restrictive_default_policy();
        update
            .filesystem
            .as_mut()
            .unwrap()
            .read_only
            .push("/opt".to_string());
        put_revision(&state, 2, &update).await;
        supervisor_loaded(&state, 2).await;
        assert_eq!(
            policy_status(&state, 2).await,
            (PolicyStatus::Pending, 1),
            "the supervisor alone does not make a revision current"
        );

        let judged = enforcer_config(&state).await;
        assert_eq!(judged.version, 2);
        let mut rejected = verdict(&judged, Admission::Rejected);
        rejected.error = "rule unsupported".to_string();
        enforcer_report(&state, rejected).await.unwrap();
        assert_eq!(policy_status(&state, 2).await, (PolicyStatus::Failed, 1));
        let accepted = stored(&state).await;
        let kept = crate::compute::accepted_enforcer_admission(&accepted)
            .expect("a rejected update keeps the accepted configuration");
        assert_eq!(kept.policy_version, 1);
        assert_eq!(kept.error, "rule unsupported");

        supervisor_loaded(&state, 2).await;
        assert_eq!(
            policy_status(&state, 2).await,
            (PolicyStatus::Failed, 1),
            "a supervisor load does not clear the enforcer's rejection"
        );

        enforcer_report(&state, verdict(&judged, Admission::Accepted))
            .await
            .unwrap();
        assert_eq!(policy_status(&state, 2).await, (PolicyStatus::Loaded, 2));
        assert_eq!(policy_status(&state, 1).await.0, PolicyStatus::Superseded);
    }

    async fn supervisor_failed(state: &Arc<crate::ServerState>, version: u32) {
        handle_report_policy_status(
            state,
            with_sandbox(
                Request::new(ReportPolicyStatusRequest {
                    sandbox_id: SANDBOX_ID.to_string(),
                    version,
                    status: PolicyStatus::Failed as i32,
                    load_error: "landlock refused".to_string(),
                }),
                SANDBOX_ID,
            ),
        )
        .await
        .unwrap();
    }

    fn update_policy() -> openshell_core::proto::SandboxPolicy {
        let mut update = openshell_policy::restrictive_default_policy();
        update
            .filesystem
            .as_mut()
            .unwrap()
            .read_only
            .push("/opt".to_string());
        update
    }

    #[tokio::test]
    async fn an_accepted_rejection_waits_for_the_supervisor_load() {
        let (state, _) = enforced_sandbox().await;
        enforcer_report(
            &state,
            verdict(&enforcer_config(&state).await, Admission::Accepted),
        )
        .await
        .unwrap();
        supervisor_loaded(&state, 1).await;
        put_revision(&state, 2, &update_policy()).await;

        let judged = enforcer_config(&state).await;
        let mut rejected = verdict(&judged, Admission::Rejected);
        rejected.error = "rule unsupported".to_string();
        enforcer_report(&state, rejected).await.unwrap();
        assert_eq!(policy_status(&state, 2).await, (PolicyStatus::Failed, 1));

        enforcer_report(&state, verdict(&judged, Admission::Accepted))
            .await
            .unwrap();
        assert_eq!(
            policy_status(&state, 2).await,
            (PolicyStatus::Pending, 1),
            "the supervisor has not loaded the revision"
        );
        supervisor_loaded(&state, 2).await;
        assert_eq!(policy_status(&state, 2).await, (PolicyStatus::Loaded, 2));
    }

    #[tokio::test]
    async fn a_late_rejection_does_not_fail_an_accepted_revision() {
        let (state, _) = enforced_sandbox().await;
        enforcer_report(
            &state,
            verdict(&enforcer_config(&state).await, Admission::Accepted),
        )
        .await
        .unwrap();
        supervisor_loaded(&state, 1).await;
        put_revision(&state, 2, &update_policy()).await;

        let judged = enforcer_config(&state).await;
        enforcer_report(&state, verdict(&judged, Admission::Accepted))
            .await
            .unwrap();
        let mut late = verdict(&judged, Admission::Rejected);
        late.error = "replica lost the node".to_string();
        enforcer_report(&state, late).await.unwrap();
        assert_eq!(policy_status(&state, 2).await, (PolicyStatus::Pending, 1));
        let sandbox = stored(&state).await;
        let status = sandbox.status.as_ref().unwrap();
        assert!(status.enforcer_admission.as_ref().unwrap().error.is_empty());
        assert!(
            !status
                .conditions
                .iter()
                .any(|condition| condition.reason == crate::compute::ENFORCER_REJECTED)
        );

        supervisor_loaded(&state, 2).await;
        assert_eq!(policy_status(&state, 2).await, (PolicyStatus::Loaded, 2));
    }

    #[tokio::test]
    async fn a_rejection_of_a_changed_configuration_is_stale() {
        let (state, _) = enforced_sandbox().await;
        let judged = enforcer_config(&state).await;
        let mut outdated = verdict(&judged, Admission::Rejected);
        outdated.policy_hash = "outdated".to_string();
        assert_eq!(
            enforcer_report(&state, outdated).await.unwrap_err().code(),
            Code::Aborted
        );
        assert!(supervisor_config(&state).await.activation_pending);
    }

    #[tokio::test]
    async fn a_rejected_update_of_an_active_sandbox_is_reported() {
        let (state, _) = enforced_sandbox().await;
        enforcer_report(
            &state,
            verdict(&enforcer_config(&state).await, Admission::Accepted),
        )
        .await
        .unwrap();
        let mut sandbox = stored(&state).await;
        let status = sandbox.status.as_mut().unwrap();
        status.configuration_admission.as_mut().unwrap().state = Admission::Accepted.into();
        state.store.put_message(&sandbox).await.unwrap();
        put_revision(&state, 2, &update_policy()).await;

        let mut rejected = verdict(&enforcer_config(&state).await, Admission::Rejected);
        rejected.error = "rule unsupported".to_string();
        enforcer_report(&state, rejected).await.unwrap();
        let sandbox = stored(&state).await;
        let condition = sandbox
            .status
            .as_ref()
            .unwrap()
            .conditions
            .iter()
            .find(|condition| condition.r#type == "DesiredConfigurationReady")
            .expect("the rejected update is reported");
        assert_eq!(condition.reason, crate::compute::ENFORCER_REJECTED);
        assert_eq!(
            condition.message,
            "The network enforcer rejected the configuration: rule unsupported"
        );
        assert_eq!(ready_reason(&sandbox), "ConfigurationAccepted");
    }

    #[tokio::test]
    async fn credentials_rotate_while_a_policy_update_is_rejected() {
        use crate::persistence::{ObjectId, ObjectName, ObjectType, ObjectWorkspace};
        use openshell_core::proto::Provider;

        let (state, _) = enforced_sandbox_with(
            openshell_policy::restrictive_default_policy(),
            vec!["work-github".to_string()],
        )
        .await;
        state
            .store
            .put_message(&test_provider("work-github", "github"))
            .await
            .unwrap();
        let accepted = enforcer_config(&state).await;
        enforcer_report(&state, verdict(&accepted, Admission::Accepted))
            .await
            .unwrap();
        supervisor_loaded(&state, 1).await;
        put_revision(&state, 2, &update_policy()).await;
        let mut rejected = verdict(&enforcer_config(&state).await, Admission::Rejected);
        rejected.error = "rule unsupported".to_string();
        enforcer_report(&state, rejected).await.unwrap();

        let mut rotated = test_provider("work-github", "github");
        rotated
            .credentials
            .insert("GITHUB_TOKEN".to_string(), "ghp-rotated".to_string());
        state
            .store
            .put_if(
                Provider::object_type(),
                rotated.object_id(),
                rotated.object_name(),
                rotated.object_workspace(),
                &rotated.encode_to_vec(),
                None,
                crate::persistence::WriteCondition::Unconditional,
            )
            .await
            .unwrap();
        let current = enforcer_config(&state).await;
        assert_ne!(
            current.provider_env_revision,
            accepted.provider_env_revision
        );

        let mut rotation = verdict(&accepted, Admission::Accepted);
        rotation.provider_env_revision = current.provider_env_revision;
        enforcer_report(&state, rotation).await.unwrap();

        let sandbox = stored(&state).await;
        let admission = crate::compute::accepted_enforcer_admission(&sandbox).unwrap();
        assert_eq!(admission.policy_version, 1);
        assert_eq!(
            admission.provider_env_revision,
            current.provider_env_revision
        );
        assert_eq!(admission.error, "rule unsupported");
        assert_eq!(
            supervisor_config(&state)
                .await
                .enforcer_provider_env_revision,
            current.provider_env_revision
        );
        assert_eq!(policy_status(&state, 2).await, (PolicyStatus::Failed, 1));
    }

    #[tokio::test]
    async fn a_supervisor_takeover_after_acceptance_is_not_held() {
        let (state, _) = enforced_sandbox().await;
        let accepted = enforcer_config(&state).await;
        enforcer_report(&state, verdict(&accepted, Admission::Accepted))
            .await
            .unwrap();
        put_revision(&state, 2, &update_policy()).await;
        let mut rejected = verdict(&enforcer_config(&state).await, Admission::Rejected);
        rejected.error = "rule unsupported".to_string();
        enforcer_report(&state, rejected).await.unwrap();

        let mut sandbox = stored(&state).await;
        sandbox
            .status
            .as_mut()
            .unwrap()
            .configuration_admission
            .as_mut()
            .unwrap()
            .instance_id = uuid::Uuid::new_v4().to_string();
        state.store.put_message(&sandbox).await.unwrap();
        let config = supervisor_config(&state).await;
        assert!(config.configuration_admitted);
        assert!(!config.activation_pending);
        assert_eq!(
            config.enforcer_provider_env_revision,
            accepted.provider_env_revision
        );
    }

    #[tokio::test]
    async fn enforcer_calls_need_the_native_network_mode() {
        let state = crate::grpc::test_support::test_server_state().await;
        let config = handle_get_sandbox_config(
            &state,
            as_enforcer(Request::new(GetSandboxConfigRequest {
                sandbox_id: SANDBOX_ID.to_string(),
                ..Default::default()
            })),
        )
        .await
        .unwrap_err();
        assert_eq!(config.code(), Code::PermissionDenied);
        let environment = handle_get_sandbox_provider_environment(
            &state,
            as_enforcer(Request::new(GetSandboxProviderEnvironmentRequest {
                sandbox_id: SANDBOX_ID.to_string(),
                ..Default::default()
            })),
        )
        .await
        .unwrap_err();
        assert_eq!(environment.code(), Code::PermissionDenied);
        let report = enforcer_report(
            &state,
            SandboxConfigurationAdmission {
                state: Admission::Accepted.into(),
                ..Default::default()
            },
        )
        .await
        .unwrap_err();
        assert_eq!(report.code(), Code::PermissionDenied);
    }

    #[tokio::test]
    async fn the_enforcer_reaches_only_native_network_sandboxes() {
        let (state, _) = enforced_sandbox().await;
        let enforcer_reads = |state: Arc<crate::ServerState>| async move {
            let config = handle_get_sandbox_config(
                &state,
                as_enforcer(Request::new(GetSandboxConfigRequest {
                    sandbox_id: SANDBOX_ID.to_string(),
                    ..Default::default()
                })),
            )
            .await
            .unwrap_err();
            let environment = handle_get_sandbox_provider_environment(
                &state,
                as_enforcer(Request::new(GetSandboxProviderEnvironmentRequest {
                    sandbox_id: SANDBOX_ID.to_string(),
                    supports_static_credential_bindings: true,
                    supports_stable_placeholder_environment_keys: true,
                })),
            )
            .await
            .unwrap_err();
            (config.code(), environment.code())
        };

        let mut stock = state
            .store
            .get_message::<Sandbox>(SANDBOX_ID)
            .await
            .unwrap()
            .unwrap();
        stock.status.as_mut().unwrap().enforcer_admission = None;
        state.store.put_message(&stock).await.unwrap();
        assert_eq!(
            enforcer_reads(state.clone()).await,
            (Code::PermissionDenied, Code::PermissionDenied)
        );

        let mut ungenerated = stock;
        ungenerated.status.as_mut().unwrap().enforcer_admission =
            Some(SandboxConfigurationAdmission {
                state: Admission::Pending.into(),
                ..Default::default()
            });
        ungenerated
            .metadata
            .as_mut()
            .unwrap()
            .annotations
            .remove(crate::auth::sandbox_session::RUNTIME_GENERATION_ANNOTATION);
        state.store.put_message(&ungenerated).await.unwrap();
        assert_eq!(
            enforcer_reads(state).await,
            (Code::FailedPrecondition, Code::FailedPrecondition)
        );
    }

    #[tokio::test]
    async fn a_rejection_keeps_the_supervisor_failure() {
        let (state, _) = enforced_sandbox().await;
        enforcer_report(
            &state,
            verdict(&enforcer_config(&state).await, Admission::Accepted),
        )
        .await
        .unwrap();
        supervisor_loaded(&state, 1).await;
        put_revision(&state, 2, &update_policy()).await;
        supervisor_failed(&state, 2).await;

        let judged = enforcer_config(&state).await;
        let mut rejected = verdict(&judged, Admission::Rejected);
        rejected.error = "rule unsupported".to_string();
        enforcer_report(&state, rejected).await.unwrap();
        enforcer_report(&state, verdict(&judged, Admission::Accepted))
            .await
            .unwrap();
        let record = state
            .store
            .get_policy_by_version(SANDBOX_ID, 2)
            .await
            .unwrap()
            .unwrap();
        assert_eq!(record.status, "failed");
        assert_eq!(record.load_error.as_deref(), Some("landlock refused"));
        assert_eq!(policy_status(&state, 2).await.1, 1);
    }

    #[tokio::test]
    async fn a_rejection_names_the_revision_when_providers_change_the_hash() {
        let (state, _) = enforced_sandbox_with(
            openshell_policy::restrictive_default_policy(),
            vec!["work-github".to_string()],
        )
        .await;
        state
            .store
            .put_message(&test_provider("work-github", "github"))
            .await
            .unwrap();
        enforcer_report(
            &state,
            verdict(&enforcer_config(&state).await, Admission::Accepted),
        )
        .await
        .unwrap();
        supervisor_loaded(&state, 1).await;
        put_revision(&state, 2, &update_policy()).await;

        let judged = enforcer_config(&state).await;
        assert_eq!(judged.version, 2);
        assert_ne!(
            judged.policy_hash,
            deterministic_policy_hash(&update_policy()),
            "the provider adds rules to the effective policy"
        );
        enforcer_report(&state, verdict(&judged, Admission::Rejected))
            .await
            .unwrap();
        assert_eq!(policy_status(&state, 2).await, (PolicyStatus::Failed, 1));
    }

    #[tokio::test]
    async fn the_enforcer_receives_each_static_credential_placeholder() {
        let (state, _) = enforced_sandbox_with(
            openshell_policy::restrictive_default_policy(),
            vec!["work-github".to_string()],
        )
        .await;
        state
            .store
            .put_message(&test_provider("work-github", "github"))
            .await
            .unwrap();
        let request = GetSandboxProviderEnvironmentRequest {
            sandbox_id: SANDBOX_ID.to_string(),
            supports_static_credential_bindings: true,
            supports_stable_placeholder_environment_keys: true,
        };
        let environment = handle_get_sandbox_provider_environment(
            &state,
            as_enforcer(Request::new(request.clone())),
        )
        .await
        .unwrap()
        .into_inner();
        let binding = &environment.static_credential_bindings["GITHUB_TOKEN"];
        let handle = environment
            .stable_placeholder_environment_keys
            .contains(&"GITHUB_TOKEN".to_string())
            .then_some(binding.workload_credential_handle.as_str());
        assert_eq!(
            environment.workload_placeholders["GITHUB_TOKEN"],
            openshell_core::secrets::workload_placeholder(
                "GITHUB_TOKEN",
                environment.provider_env_revision,
                handle
            )
        );

        let supervisor = handle_get_sandbox_provider_environment(
            &state,
            with_sandbox(Request::new(request), SANDBOX_ID),
        )
        .await
        .unwrap()
        .into_inner();
        assert!(supervisor.workload_placeholders.is_empty());

        for (bindings, stable) in [(false, true), (true, false)] {
            let error = handle_get_sandbox_provider_environment(
                &state,
                as_enforcer(Request::new(GetSandboxProviderEnvironmentRequest {
                    sandbox_id: SANDBOX_ID.to_string(),
                    supports_static_credential_bindings: bindings,
                    supports_stable_placeholder_environment_keys: stable,
                })),
            )
            .await
            .unwrap_err();
            assert_eq!(error.code(), Code::InvalidArgument);
        }
    }

    #[tokio::test]
    async fn native_network_refuses_built_in_middleware_and_sends_no_services() {
        let mut policy = openshell_policy::restrictive_default_policy();
        policy.network_middlewares.insert(
            "scan".to_string(),
            NetworkMiddlewareConfig {
                middleware: "openshell/regex".to_string(),
                ..Default::default()
            },
        );
        let (mut state, _) = enforced_sandbox_with(policy.clone(), Vec::new()).await;
        let registry = Arc::new(
            openshell_supervisor_middleware::MiddlewareRegistry::connect_services(
                openshell_supervisor_middleware_builtins::services(),
                Vec::new(),
            )
            .await
            .unwrap(),
        );
        Arc::get_mut(&mut state).unwrap().middleware_registry = registry;
        let judged = enforcer_config(&state).await;
        assert!(!judged.configuration_admitted);
        let error = crate::middleware::validate_policy_for_gateway(&state, &policy)
            .await
            .unwrap_err();
        assert_eq!(error.code(), Code::InvalidArgument);
        assert!(error.message().contains("native-network mode"), "{error}");

        let (state, _) = enforced_sandbox().await;
        assert!(
            enforcer_config(&state)
                .await
                .supervisor_middleware_services
                .is_empty()
        );
    }
}
