// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![cfg(feature = "e2e-kubernetes-shared-supervisor-node")]

//! One shared supervisor per node (`supervisor_topology = "node"`) on a
//! cluster of at least two nodes.

mod shared_supervisor;

use std::collections::{BTreeMap, BTreeSet};
use std::process::Stdio;
use std::time::Duration;

use openshell_e2e::harness::cli::{run_cli, wait_for_sandbox_phase};
use openshell_e2e::harness::sandbox::SandboxGuard;
use shared_supervisor::{
    ATTACH_TIMEOUT, ATTACHED, HostEndpoint, call_host, counts_past, create, generation, kubectl,
    kubectl_command, kubectl_json, main_process, owner_of, policy, ready_spare, release_namespace,
    supervisor_logs, supervisor_pod_items, wait_for_owner, wait_until_attached,
};

/// Bound on a deleted node supervisor's replacement starting, attaching, and
/// re-adopting its node's instances.
const READOPT_DEADLINE: Duration = Duration::from_mins(3);
/// What the gateway answers a supervisor whose member ID is not its node.
const MEMBER_MISMATCH: &str = "is not the node its identity token proves";
const FORGED_POD: &str = "openshell-e2e-forged-supervisor";
const WARM_TEMPLATE: &str = "e2e-node-warm";

/// Running supervisor Pods by name, with the node each runs on.
async fn supervisor_nodes() -> BTreeMap<String, String> {
    supervisor_pod_items()
        .await
        .iter()
        .filter(|pod| {
            pod["metadata"]["deletionTimestamp"].is_null() && pod["status"]["phase"] == "Running"
        })
        .filter_map(|pod| {
            Some((
                pod["metadata"]["name"].as_str()?.to_string(),
                pod["spec"]["nodeName"].as_str()?.to_string(),
            ))
        })
        .collect()
}

/// [`kubectl_command`] run to completion, for use in `Drop`.
fn blocking_kubectl(args: &[&str]) {
    let _ = kubectl_command()
        .into_std()
        .args(args)
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status();
}

/// Keeps new Pods off a node until dropped.
struct Cordoned(String);

impl Cordoned {
    async fn new(node: &str) -> Self {
        kubectl(&["cordon", node]).await;
        Self(node.to_string())
    }
}

impl Drop for Cordoned {
    fn drop(&mut self) {
        blocking_kubectl(&["uncordon", &self.0]);
    }
}

/// Deletes a test-created Pod when dropped.
struct TestPod(String);

impl Drop for TestPod {
    fn drop(&mut self) {
        blocking_kubectl(&[
            "-n",
            &release_namespace(),
            "delete",
            "pod",
            &self.0,
            "--ignore-not-found",
            "--wait=false",
        ]);
    }
}

#[tokio::test]
#[allow(clippy::too_many_lines)]
async fn each_workload_is_served_by_its_own_nodes_supervisor() {
    let nodes = supervisor_nodes().await;
    let distinct: BTreeSet<&String> = nodes.values().collect();
    assert!(
        distinct.len() >= 2,
        "the node topology needs supervisors on at least two nodes: {nodes:?}"
    );
    wait_until_attached(&nodes.keys().cloned().collect::<Vec<_>>()).await;
    let endpoint = HostEndpoint::start().await;
    let policy = policy(endpoint.port);

    // The first sandbox lands wherever the scheduler puts it; the second is
    // kept off that node so the two run on different nodes.
    let mut first = create(&policy).await;
    let first_generation = generation(&first.name).await;
    let first_node = first_generation
        .workload_node
        .clone()
        .expect("the first workload is scheduled");
    let mut second = {
        let _cordoned = Cordoned::new(&first_node).await;
        create(&policy).await
    };
    let second_generation = generation(&second.name).await;
    let second_node = second_generation
        .workload_node
        .clone()
        .expect("the second workload is scheduled");
    assert_ne!(first_node, second_node);

    let mut owners = Vec::new();
    for (sandbox, sandbox_generation, node) in [
        (&first, &first_generation, &first_node),
        (&second, &second_generation, &second_node),
    ] {
        assert_eq!(
            sandbox_generation.member.as_ref(),
            Some(node),
            "{} records its workload's node as its member",
            sandbox.name
        );
        let owner = wait_for_owner(&sandbox_generation.route).await;
        assert_eq!(
            nodes.get(&owner),
            Some(node),
            "{} is served by {owner}, not by the supervisor on {node}",
            sandbox.name
        );
        assert_eq!(call_host(sandbox, endpoint.port).await, "HA_OK");
        owners.push(owner);
    }
    let [first_owner, second_owner] = owners.as_slice() else {
        unreachable!()
    };

    // Restarting the first node's supervisor re-adopts its running workload
    // on the same node; the other node's sandbox keeps its owner.
    let before = main_process(&first).await.expect("main process before");
    kubectl(&[
        "-n",
        &release_namespace(),
        "delete",
        "pod",
        first_owner,
        "--wait=false",
    ])
    .await;
    let replacement = tokio::time::timeout(READOPT_DEADLINE, async {
        loop {
            if let Some((pod, _)) = supervisor_nodes()
                .await
                .into_iter()
                .find(|(pod, node)| pod != first_owner && *node == first_node)
            {
                return pod;
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("no supervisor replaced {first_owner} on {first_node}"));
    wait_until_attached(std::slice::from_ref(&replacement)).await;
    let adopted = tokio::time::timeout(READOPT_DEADLINE, async {
        loop {
            if owner_of(&first_generation.route).await.as_ref() == Some(&replacement) {
                return;
            }
            tokio::time::sleep(Duration::from_secs(1)).await;
        }
    })
    .await;
    assert!(
        adopted.is_ok(),
        "{replacement} did not re-adopt {} within {READOPT_DEADLINE:?}",
        first_generation.route
    );
    counts_past(&first, &before).await;
    assert_eq!(generation(&first.name).await, first_generation);
    assert_eq!(call_host(&first, endpoint.port).await, "HA_OK");
    assert_eq!(
        owner_of(&second_generation.route).await.as_ref(),
        Some(second_owner)
    );

    first.cleanup().await;
    second.cleanup().await;
}

#[tokio::test]
async fn a_supervisor_claiming_another_nodes_member_id_is_refused() {
    let nodes = supervisor_nodes().await;
    let mut by_node: BTreeMap<&String, &String> = BTreeMap::new();
    for (pod, node) in &nodes {
        by_node.entry(node).or_insert(pod);
    }
    let mut pairs = by_node.into_iter();
    let (Some((node, pod)), Some((other_node, other_pod))) = (pairs.next(), pairs.next()) else {
        panic!("the node topology needs supervisors on at least two nodes: {nodes:?}");
    };
    wait_until_attached(&[pod.clone(), other_pod.clone()]).await;

    // A copy of the genuine supervisor Pod on `node`: the same ServiceAccount,
    // shared supervisor token, and identity token, but the other node's
    // member ID and labels no Service or DaemonSet selects.
    let mut forged =
        kubectl_json(&["-n", &release_namespace(), "get", "pod", pod, "-o", "json"]).await;
    forged["metadata"] = serde_json::json!({
        "name": FORGED_POD,
        "namespace": release_namespace(),
        "labels": {"app.kubernetes.io/name": FORGED_POD},
    });
    forged.as_object_mut().expect("Pod object").remove("status");
    let env = forged["spec"]["containers"][0]["env"]
        .as_array_mut()
        .expect("supervisor env");
    let member = env
        .iter_mut()
        .find(|entry| entry["name"] == "OPENSHELL_SUPERVISOR_POOL_MEMBER_ID")
        .expect("pool member ID env");
    *member = serde_json::json!({
        "name": "OPENSHELL_SUPERVISOR_POOL_MEMBER_ID",
        "value": other_node,
    });
    let mut manifest = tempfile::Builder::new()
        .suffix(".json")
        .tempfile()
        .expect("create Pod manifest");
    std::io::Write::write_all(&mut manifest, forged.to_string().as_bytes())
        .expect("write Pod manifest");
    let _forged = TestPod(FORGED_POD.to_string());
    kubectl(&[
        "-n",
        &release_namespace(),
        "create",
        "-f",
        manifest.path().to_str().expect("UTF-8 manifest path"),
    ])
    .await;

    let refused = tokio::time::timeout(ATTACH_TIMEOUT, async {
        loop {
            let logs = supervisor_logs(FORGED_POD).await.unwrap_or_default();
            assert!(
                !logs.contains(ATTACHED),
                "the gateway accepted a supervisor on {node} claiming {other_node}:\n{logs}"
            );
            if logs.contains(MEMBER_MISMATCH) {
                return;
            }
            tokio::time::sleep(Duration::from_secs(2)).await;
        }
    })
    .await;
    assert!(
        refused.is_ok(),
        "the forged supervisor was not refused within {ATTACH_TIMEOUT:?}:\n{}",
        supervisor_logs(FORGED_POD).await.unwrap_or_default()
    );
    // The genuine member of the claimed node stays attached.
    wait_until_attached(std::slice::from_ref(other_pod)).await;
}

#[tokio::test]
async fn warm_spares_reserve_on_their_nodes_supervisor() {
    let nodes = supervisor_nodes().await;
    wait_until_attached(&nodes.keys().cloned().collect::<Vec<_>>()).await;
    let (output, code) = run_cli(&[
        "sandbox",
        "template",
        "create",
        WARM_TEMPLATE,
        "--image",
        "nvcr.io/nvidia/base/ubuntu:24.04",
        "--ready-within",
        "5s",
        "--max-burst",
        "1",
    ])
    .await;
    assert_eq!(code, 0, "{output}");
    let spare = ready_spare(None).await;
    let annotations = &spare["metadata"]["annotations"];
    let record: serde_json::Value =
        serde_json::from_str(annotations["openshell.ai/warm-runtime"].as_str().unwrap()).unwrap();
    let session = record["session_id"].as_str().unwrap();
    let pod = kubectl_json(&[
        "-n",
        spare["metadata"]["namespace"].as_str().unwrap(),
        "get",
        "pod",
        spare["metadata"]["name"].as_str().unwrap(),
        "-o",
        "json",
    ])
    .await;
    let spare_node = pod["spec"]["nodeName"]
        .as_str()
        .expect("a ready spare is scheduled")
        .to_string();
    assert_eq!(annotations["openshell.ai/sandbox-runtime-node"], spare_node);

    let mut sandbox = SandboxGuard::create(&["--template", WARM_TEMPLATE])
        .await
        .expect("claim warm runtime");
    wait_for_sandbox_phase(&sandbox.name, "Ready", Duration::from_mins(2))
        .await
        .unwrap();
    let claimed = generation(&sandbox.name).await;
    assert_eq!(claimed.runtime, session, "create claims the ready spare");
    assert_eq!(claimed.route, format!("rt-{session}"));
    assert_eq!(claimed.workload_node.as_ref(), Some(&spare_node));
    assert_eq!(
        claimed.member.as_ref(),
        Some(&spare_node),
        "the claimed spare records the node topology and its node"
    );
    let owner = wait_for_owner(&claimed.route).await;
    assert_eq!(
        nodes.get(&owner),
        Some(&spare_node),
        "the spare is served by {owner}, not by the supervisor on {spare_node}"
    );
    assert!(
        sandbox
            .exec(&["sh", "-c", "printf warm-node-ok"])
            .await
            .unwrap()
            .contains("warm-node-ok")
    );
    sandbox.cleanup().await;
    let (output, code) = run_cli(&["sandbox", "template", "delete", WARM_TEMPLATE]).await;
    assert_eq!(code, 0, "{output}");
}
