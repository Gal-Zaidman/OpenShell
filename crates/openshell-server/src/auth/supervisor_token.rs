// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The supervisor token: the credential of the gateway's shared supervisor
//! for the private assignment stream.
//!
//! The token is minted and verified by the launch-signing
//! [`super::sandbox_jwt::SandboxSessionJwtAuthority`] with the same Ed25519
//! key, key ID, and gateway identity as the sandbox session tokens, under a
//! distinct profile (`typ`, subject, claims), so no sandbox, extension, user,
//! or peer credential is accepted on the stream and the supervisor token is
//! accepted nowhere else. The enforcer token of an external enforcer host is a
//! second profile of the same authority with its own `typ` and subject. A
//! pod-bound token for the role's `ServiceAccount` that accompanies either
//! must verify, and may be required. [`SupervisorTokenAuthenticator`] slots
//! both verifiers into the gateway's authenticator chain.

use std::sync::Arc;

use async_trait::async_trait;
use jsonwebtoken::decode_header;
use openshell_core::jwt::{ENFORCER_JWT_TYPE, SUPERVISOR_JWT_TYPE};
use openshell_supervisor_control::{HOST_IDENTITY_TOKEN_HEADER, HostIdentity, HostRole};

use super::authenticator::{
    AuthFailureReason, AuthMechanism, AuthRejection, Authentication, Authenticator,
    bearer_credential,
};
use super::peer::GatewayPeerIdentityResolver;
use super::principal::{Principal, SupervisorPrincipal};
use super::sandbox_jwt::SandboxSessionJwtAuthority;

/// Authenticates bearers typed as supervisor tokens. Any other bearer is not
/// this authenticator's business; a supervisor-typed bearer that fails
/// verification ends the chain.
pub struct SupervisorTokenAuthenticator {
    authority: Arc<SandboxSessionJwtAuthority>,
    supervisor_identity: Option<IdentityCheck>,
    enforcer_identity: Option<IdentityCheck>,
}

struct IdentityCheck {
    resolver: Arc<dyn GatewayPeerIdentityResolver>,
    required: bool,
}

impl SupervisorTokenAuthenticator {
    pub fn new(authority: Arc<SandboxSessionJwtAuthority>) -> Self {
        Self {
            authority,
            supervisor_identity: None,
            enforcer_identity: None,
        }
    }

    /// Accept `role`'s host tokens only when the identity token in
    /// [`HOST_IDENTITY_TOKEN_HEADER`] resolves through `resolver`, or, unless
    /// `required`, is absent. Without a resolver, every token of the role is
    /// refused.
    #[must_use]
    pub fn with_identity_resolver(
        mut self,
        role: HostRole,
        resolver: Arc<dyn GatewayPeerIdentityResolver>,
        required: bool,
    ) -> Self {
        let check = Some(IdentityCheck { resolver, required });
        match role {
            HostRole::Supervisor => self.supervisor_identity = check,
            HostRole::Enforcer => self.enforcer_identity = check,
        }
        self
    }

    /// The node the host's Pod runs on, or `None` for a host that sent no
    /// identity token where none is required. Resolved only after the host
    /// token verified, so callers without it can't trigger a `TokenReview`.
    async fn resolve_identity(
        &self,
        role: HostRole,
        headers: &http::HeaderMap,
    ) -> Result<Option<String>, AuthRejection> {
        let (check, name) = match role {
            HostRole::Supervisor => (&self.supervisor_identity, "supervisor"),
            HostRole::Enforcer => (&self.enforcer_identity, "enforcer"),
        };
        let refuse = |reason, message: String| {
            AuthRejection::new(
                AuthMechanism::SupervisorToken,
                reason,
                tonic::Status::unauthenticated(message),
            )
        };
        let Some(check) = check else {
            return Err(refuse(
                AuthFailureReason::InvalidCredential,
                format!("this gateway accepts no {name}"),
            ));
        };
        let Some(token) = headers
            .get(HOST_IDENTITY_TOKEN_HEADER)
            .and_then(|value| value.to_str().ok())
            .filter(|value| !value.is_empty())
        else {
            if check.required {
                return Err(refuse(
                    AuthFailureReason::MissingCredential,
                    format!("{name} identity token is required"),
                ));
            }
            return Ok(None);
        };
        let identity = check
            .resolver
            .resolve(token)
            .await
            .map_err(|rejection| {
                AuthRejection::new(
                    AuthMechanism::SupervisorToken,
                    rejection.reason,
                    tonic::Status::new(
                        rejection.status.code(),
                        format!("{name} identity: {}", rejection.status.message()),
                    ),
                )
            })?
            .ok_or_else(|| {
                refuse(
                    AuthFailureReason::InvalidCredential,
                    format!("{name} identity token is invalid"),
                )
            })?;
        identity.node_name.map(Some).ok_or_else(|| {
            refuse(
                AuthFailureReason::InvalidCredential,
                format!("{name} identity token names an unscheduled pod"),
            )
        })
    }
}

impl std::fmt::Debug for SupervisorTokenAuthenticator {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("SupervisorTokenAuthenticator")
            .finish_non_exhaustive()
    }
}

#[async_trait]
impl Authenticator for SupervisorTokenAuthenticator {
    async fn authenticate(
        &self,
        headers: &http::HeaderMap,
        _path: &str,
    ) -> Result<Authentication, AuthRejection> {
        let Some(token) = bearer_credential(headers) else {
            return Ok(Authentication::NotApplicable);
        };
        let Ok(header) = decode_header(token) else {
            return Ok(Authentication::NotApplicable);
        };
        let (authenticated, role) = match header.typ.as_deref() {
            Some(SUPERVISOR_JWT_TYPE) => (
                self.authority.verify_supervisor_token(token)?,
                HostRole::Supervisor,
            ),
            Some(ENFORCER_JWT_TYPE) => (
                self.authority.verify_enforcer_token(token)?,
                HostRole::Enforcer,
            ),
            _ => return Ok(Authentication::NotApplicable),
        };
        let node = self.resolve_identity(role, headers).await?;
        Ok(Authentication::Accepted(Principal::Supervisor(
            SupervisorPrincipal {
                identity: HostIdentity {
                    subject: authenticated.subject,
                    token_id: authenticated.token_id.to_string(),
                    expires_at: authenticated.expires_at,
                    // An enforcer is no node's supervisor.
                    node: node.filter(|_| role == HostRole::Supervisor),
                    role,
                },
            },
        )))
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use super::*;
    use crate::auth::peer::test_support::FakeGatewayPeerResolver;
    use openshell_bootstrap::jwt::generate_jwt_key;

    const ATTACH: &str = "/openshell.supervisor.host.v1.SupervisorHost/Attach";

    fn authority(gateway_id: &str) -> Arc<SandboxSessionJwtAuthority> {
        let material = generate_jwt_key().expect("jwt key");
        Arc::new(
            SandboxSessionJwtAuthority::from_pem(
                material.signing_key_pem.as_bytes(),
                material.public_key_pem.as_bytes(),
                material.kid,
                gateway_id,
                None,
            )
            .expect("authority"),
        )
    }

    fn headers(token: &str) -> http::HeaderMap {
        let mut headers = http::HeaderMap::new();
        headers.insert(
            http::header::AUTHORIZATION,
            format!("Bearer {token}").parse().unwrap(),
        );
        headers
    }

    fn with_identity(token: &str) -> http::HeaderMap {
        let mut headers = headers(token);
        headers.insert(HOST_IDENTITY_TOKEN_HEADER, "pod-token".parse().unwrap());
        headers
    }

    fn resolving(node_name: Option<&str>) -> Arc<FakeGatewayPeerResolver> {
        Arc::new(FakeGatewayPeerResolver::returning(Ok(Some(
            crate::auth::peer::ResolvedGatewayPeerIdentity {
                pod_name: "openshell-supervisor-abc".to_string(),
                pod_uid: "uid".to_string(),
                node_name: node_name.map(ToString::to_string),
            },
        ))))
    }

    fn accepting(gateway: Arc<SandboxSessionJwtAuthority>) -> SupervisorTokenAuthenticator {
        SupervisorTokenAuthenticator::new(gateway).with_identity_resolver(
            HostRole::Supervisor,
            resolving(Some("node-a")),
            true,
        )
    }

    #[tokio::test]
    async fn supervisor_tokens_authenticate_only_as_the_supervisor() {
        let gateway = authority("test-gateway");
        let minted = gateway
            .mint_supervisor_token(Duration::from_mins(15))
            .expect("mint");
        let authenticator = accepting(gateway.clone());

        let accepted = authenticator
            .authenticate(&with_identity(minted.token.expose_secret()), ATTACH)
            .await
            .expect("valid token");
        match accepted {
            Authentication::Accepted(Principal::Supervisor(supervisor)) => {
                assert_eq!(
                    supervisor.identity.subject,
                    "openshell-supervisor:test-gateway"
                );
                assert_eq!(supervisor.identity.token_id, minted.token_id.to_string());
                assert_eq!(supervisor.identity.expires_at, minted.expires_at);
                assert_eq!(supervisor.identity.role, HostRole::Supervisor);
            }
            other => panic!("unexpected outcome {other:?}"),
        }

        // Session tokens of the same authority, opaque bearers, and non-JWT
        // bearers fall through to the other authenticators.
        let identity = crate::auth::sandbox_session::PersistedSandboxIdentity::new().unwrap();
        let launch = gateway
            .mint_persisted_launch("sandbox-a", &identity)
            .unwrap();
        for bearer in [
            launch.supervisor.gateway_token.expose_secret(),
            "opaque-user-token",
            "a.b.c",
        ] {
            assert!(matches!(
                authenticator
                    .authenticate(&with_identity(bearer), ATTACH)
                    .await
                    .unwrap(),
                Authentication::NotApplicable
            ));
        }
        // And the session verifier refuses the supervisor token.
        assert!(
            gateway
                .verify_gateway_token(minted.token.expose_secret())
                .is_err()
        );

        // A supervisor-typed token signed by another gateway's key fails
        // closed, as does one for another gateway identity.
        let other_key = authority("test-gateway");
        let foreign = other_key
            .mint_supervisor_token(Duration::from_mins(15))
            .unwrap();
        let rejection = authenticator
            .authenticate(&with_identity(foreign.token.expose_secret()), ATTACH)
            .await
            .expect_err("foreign key must be rejected");
        assert_eq!(rejection.mechanism, AuthMechanism::SupervisorToken);
        assert_eq!(rejection.reason, AuthFailureReason::InvalidCredential);
        assert_eq!(rejection.status.code(), tonic::Code::Unauthenticated);
        let other_gateway = authority("other-gateway");
        let rejection = accepting(other_gateway.clone())
            .authenticate(
                &with_identity(
                    other_gateway
                        .mint_supervisor_token(Duration::from_mins(15))
                        .unwrap()
                        .token
                        .expose_secret(),
                ),
                ATTACH,
            )
            .await
            .expect("own token verifies");
        assert!(matches!(rejection, Authentication::Accepted(_)));
    }

    #[tokio::test]
    async fn host_tokens_require_their_roles_pod_identity_after_they_verify() {
        let gateway = authority("test-gateway");
        let supervisor = gateway
            .mint_supervisor_token(Duration::from_mins(15))
            .unwrap();
        let enforcer = gateway
            .mint_enforcer_token(Duration::from_mins(15))
            .unwrap();
        let supervisors = resolving(Some("node-a"));
        let enforcers = resolving(Some("node-b"));
        let authenticator = SupervisorTokenAuthenticator::new(gateway.clone())
            .with_identity_resolver(HostRole::Supervisor, supervisors.clone(), true)
            .with_identity_resolver(HostRole::Enforcer, enforcers.clone(), true);

        for (token, role, node) in [
            (&supervisor, HostRole::Supervisor, Some("node-a")),
            (&enforcer, HostRole::Enforcer, None),
        ] {
            match authenticator
                .authenticate(&with_identity(token.token.expose_secret()), ATTACH)
                .await
                .expect("valid host token")
            {
                Authentication::Accepted(Principal::Supervisor(host)) => {
                    assert_eq!(host.identity.role, role);
                    assert_eq!(host.identity.node.as_deref(), node);
                }
                other => panic!("unexpected outcome {other:?}"),
            }

            let missing = authenticator
                .authenticate(&headers(token.token.expose_secret()), ATTACH)
                .await
                .expect_err("a host token alone must be refused");
            assert_eq!(missing.reason, AuthFailureReason::MissingCredential);
            assert_eq!(missing.status.code(), tonic::Code::Unauthenticated);
        }
        // Each role's identity token went to that role's resolver only.
        assert_eq!(*supervisors.seen_tokens.lock().unwrap(), ["pod-token"]);
        assert_eq!(*enforcers.seen_tokens.lock().unwrap(), ["pod-token"]);

        // A forged host token never reaches a resolver.
        let foreign = authority("test-gateway");
        for forged in [
            foreign
                .mint_supervisor_token(Duration::from_mins(15))
                .unwrap(),
            foreign
                .mint_enforcer_token(Duration::from_mins(15))
                .unwrap(),
        ] {
            assert!(
                authenticator
                    .authenticate(&with_identity(forged.token.expose_secret()), ATTACH)
                    .await
                    .is_err()
            );
        }
        assert_eq!(supervisors.seen_tokens.lock().unwrap().len(), 1);
        assert_eq!(enforcers.seen_tokens.lock().unwrap().len(), 1);

        // Unless required, a supervisor without an identity token attaches
        // with no node, but one it sends is still verified.
        let optional = SupervisorTokenAuthenticator::new(gateway.clone()).with_identity_resolver(
            HostRole::Supervisor,
            supervisors.clone(),
            false,
        );
        match optional
            .authenticate(&headers(supervisor.token.expose_secret()), ATTACH)
            .await
            .unwrap()
        {
            Authentication::Accepted(Principal::Supervisor(host)) => {
                assert_eq!(host.identity.node, None);
            }
            other => panic!("unexpected outcome {other:?}"),
        }
        assert_eq!(supervisors.seen_tokens.lock().unwrap().len(), 1);
        assert!(
            SupervisorTokenAuthenticator::new(gateway.clone())
                .with_identity_resolver(
                    HostRole::Supervisor,
                    Arc::new(FakeGatewayPeerResolver::returning(Ok(None))),
                    false
                )
                .authenticate(&with_identity(supervisor.token.expose_secret()), ATTACH)
                .await
                .is_err()
        );
    }

    #[tokio::test]
    async fn host_tokens_are_refused_without_a_valid_pod_identity() {
        let gateway = authority("test-gateway");
        let minted = gateway
            .mint_supervisor_token(Duration::from_mins(15))
            .unwrap();
        let headers = with_identity(minted.token.expose_secret());

        let unconfigured = SupervisorTokenAuthenticator::new(gateway.clone())
            .with_identity_resolver(HostRole::Enforcer, resolving(Some("node-a")), true)
            .authenticate(&headers, ATTACH)
            .await
            .expect_err("a gateway without a supervisor account accepts no supervisor");
        assert_eq!(unconfigured.reason, AuthFailureReason::InvalidCredential);

        let unknown = SupervisorTokenAuthenticator::new(gateway.clone())
            .with_identity_resolver(
                HostRole::Supervisor,
                Arc::new(FakeGatewayPeerResolver::returning(Ok(None))),
                true,
            )
            .authenticate(&headers, ATTACH)
            .await
            .expect_err("an identity token for another account must be refused");
        assert_eq!(unknown.reason, AuthFailureReason::InvalidCredential);
        assert_eq!(unknown.status.code(), tonic::Code::Unauthenticated);

        let unscheduled = SupervisorTokenAuthenticator::new(gateway)
            .with_identity_resolver(HostRole::Supervisor, resolving(None), true)
            .authenticate(&headers, ATTACH)
            .await
            .expect_err("an unscheduled pod proves no node");
        assert_eq!(unscheduled.mechanism, AuthMechanism::SupervisorToken);
    }
}
