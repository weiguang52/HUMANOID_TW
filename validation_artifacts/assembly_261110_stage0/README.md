# Current Stage0 status - 2026-12-08

**Gate0 is incomplete; 0 PPO, no Stage1, original default entrypoints retained.**

| Gate | Actual current status |
| --- | --- |
| Geometry/inertial symmetry | Original geometry preserved per user clarification; paired mass/COM/inertia mirrored. Original geometry reflection residuals reported. |
|100-pose31-body FK| Native28/ankle0 and separate full30 source-URDF scopes pass CPU/Isaac audits. |
| Real servo dynamics | All30 pulse and16-pair mirror tests measured; boundary max0.022335rad and interior max0.003869rad reported, not exact dynamic equivalence. |
| Nominal standing | Correct explicit initial state holds2s, Fz8.86124N matches weight. Original failed initial-state result retained; no long-term/motion claim. |
| Native CTest |20/23 pass;3 missing-resource failures. |
| Four representative clips | Not executed:445/447 exact collision meshes available. Head/waist transfers failed; repeated route stopped and reported to issue22. Resource gate actually rejects missing head before any clip execution. |
| USD | Five LFS pointers match local hashes; provider upload confirmation obtained. Independent full readback SHA verification pending. Composed layers and installed SDK OmniPBR module availability checked, not shader compilation. |

See [remaining_resource_blocker.json](remaining_resource_blocker.json),
[USD dependency audit](usd_dependency_audit.json) and
[USD publication receipt](usd_lfs_publication_receipt.json).
The following dated sections preserve the complete chronology, including
historical failures that were subsequently fixed.

---

# Issue22 Stage0 — in progress, not accepted

[Issue22](https://github.com/weiguang52/HUMANOID_TW/issues/22).
Branch: `tw/assembly-261110-rl`, base57be6bad. **0 PPO steps**.
Old default configuration and assets are untouched.

## Goal, plan and acceptance

Build opt-in Assembly_261110 30DoF S74x33 URDF/USD; pin cpp14a9a993 direct mapping;
audit31 body frames across Pinocchio/MuJoCo/Isaac (100 random samples and
000113/000672/000433/000071, position<1e-5m, rotation<1e-4rad), zero clipping,
sole eight-corner clearance, mass/inertia/limits, real servo step/standing and
fixed-base no-contact one-step reflection. Commit evidence here and await review.
No PPO or Stage1.

## Clarification

User explicitly chose **preserve original geometry; symmetrize mass and inertia**.
Original IK/TBC zero-pose FK is identical, but their shared geometry has ~0.125mm
shoulder/hand and0.100mm ankle reflection residual. Exact geometric symmetry
cannot also keep both original frames within0.01mm.
Every joint origin/axis/type/parent/child and visual mesh is retained.
The new sole box is the specified explicit collision change.
Mass, COM and inertia are mirrored in a common native zero-pose world frame
(x=0 sagittal plane; native+y forward/-x left). This is not a claim of exact
geometric or complete dynamic reflection equivariance.

## Verified

- Derived URDF: original0.93900392kg ->0.9032866773kg; all31 inertial before/after
  values retained; zero-pose inertial mirror residual<=2.78e-17.
- Actual pinned C++28-joint limits parsed, including float32 semantics;
  ankle rolls±0.79rad. New direct contract uses same names/sign and zero offsets.
- S74x33 box copies actual TBC sole:74x33x3mm, +7.5mm forward from original sole;
  terminal foot body names and local rotations retained.
- True independent Pinocchio2.7 vs actual original TBC MuJoCo S74x33:
  100 random28-axis samples, seed22, all31 links.
  Position max1.1361e-7m; rotation max7.3255e-9rad.
  Original30-axis and derived inertial URDF give the same FK.
  Ankle roll is zero here because original IK fixes those two joints.
  This is a CPU two-engine gate, not full30-axis/three-engine acceptance.
-4 unit tests pass against actual TBC ServoBank and deque delay semantics:
  4096x6 random torque/saturation comparisons, exact10/5ms delay boundaries,
  partial reset and invalid nonintegral-delay rejection.
  Passive armature/friction are declared, not yet physically validated.
-78 pinned upstream C++/header/test/config/URDF files fetched remotely with blob hashes.

## Blocker and unverified work

Headless Isaac USD conversion entered uninterruptible kernel **D/drm_open**
before simulator initialization. Existing unrelated renderer159975 has the same
state for>10hours; GPU memory is mostly free. New converter238398 is recorded
and termination requested; old renderer untouched. No GPU reset or server restart.
This is evidence of a graphics driver-open block, not invalid URDF or memory shortage.
Administrator investigation of the host/device state is needed. Restart is a possible recovery, not a proven necessary fix.

USD, Isaac FK, per-motion retarget/50Hz export, full30-axis ankle validation,
open-loop step/static support force and one-step mirror dynamics **remain unverified**.
Native collision-guard build dependencies must also be restored and pinned.
Do not substitute old coordinate policies, relax acceptance, disable collision
constraints or launch PPO.

## Resume

1. Recover host graphics driver; check recorded converter exited before one retry.
2. Build collision dependencies and pinned cpp with quality profile/QP-only16mm,
   neck±30deg and90Hz same-direction leg yaw.
3. Complete direct28->30 reference pipeline and four motion clips without clipping.
4. Build/audit USD, opt-in Isaac servo/config and independent three-engine FK.
5. Run paired real-servo step/standing/contact and suspended mirror diagnostics.
   Observation5ms delay belongs to controller sensing; motor internal encoder
   feedback remains instantaneous as in TBC.
6. Report all residual geometry asymmetry and actual physics errors, publish,
   wait for Gate0 review. Any motion video delivery includes colored front/side,
   legend and original HumanML3D source skeleton at source fps.

## Evidence and reproduction

- scripts/assembly_261110/audit_source_preflight.py and source_preflight.json
- build_asset.py, assets/assembly_261110/contract.json and asset_audit.json
- pinocchio_fk.py, audit_cpu_fk.py, cpu_fk_audit.json and random100_pinocchio.npz
- servo_core.py, test_servo_core.py and servo_core_tests.log
- python_isaac.sh, pinocchio_fk.log, usd_conversion.log, runtime_blocker.json
- clarification.json

The launcher reuses existing Isaac bundledNumPy1.26/Pinocchio2.7/Torch2.7 and CUDA
libraries without installing into the system disk or mutating the old environment.
It cannot fix kernel driver state. Everything remains on the remote data disk;
no mounted files copied locally.

## 2026-12-05 continuation: direct mapping gate

Implemented an explicit name-ordered28-to30 mapping with ankle zeros, no sign or
zero-offset changes, and strict rejection of nonfinite data, wrong/duplicate names
and out-of-limit values. No clipping is performed. Combined servo/mapping tests:
9 passed (contract_tests.log). This is an interface gate, not actual retargeting,
resampling, motion quality or Isaac FK evidence. Driver process238398 remains
D/drm_open. All remaining Stage0 requirements above still apply.

## Native build update: compiled, runtime gates incomplete

Pinocchio3.8/Coal3/ProxSuite0.7.2 and Ruckig0.19.4 were restored into an isolated
data-disk prefix. Profile STG65e9fd65 and5dba6d39 lack interfaces called by pinned
cpp14a9a993. STG62ee0e03 includes those interfaces and builds without changing cpp
or disabling collision constraints. Matched STG and tw_retarget compiled/installed
successfully. urdfdom4.0.1 and tinyxml2 10.0.0 fix the actual required shared-library
ABIs; ldd has no unresolved libraries. --help enters CLI and returns missing-value
error: this is not a passing motion/function test.

Collision URDFs require447 distinct mesh resources. Per-file API reads repeatedly
failed IncompleteRead, including after bounded retries. A fixed-commit archive
attempt timed out after90s with2084869 bytes and was not extracted. Stop repeating
that download route; resources and collision tests remain incomplete. Existing
verified files remain remote. Isaac still blocked by kernel drm_open.

See native_build_receipt.json and actual logs. No full Gate0 acceptance, no PPO.

## DRM diagnosis clarification

Both blocked openat syscalls target /dev/dri/renderD131. Device nodes exist and
have read/write permissions; CUDA query works. Kernel logs/stack are inaccessible
inside this container. This proves a device-open stall, not driver corruption.
No restart has been performed or proven necessary. See drm_readonly_diagnostic.json.

## 2026-12-08 restart and actual USD/FK progress

After server restart Isaac opens and executes GPU physics; a standalone10-step
smoke timed out during close, while USD conversion and static audit exit0.
The importer initially returned0 but produced empty layers because hyphenated
mesh basenames became invalid USD prim paths. Derived filenames now use safe
identifiers, preserving source mesh bytes and all joint/inertial values.
Conversion now produces a24.9MB base layer,31 rigid bodies/30 revolute joints,
mass0.9032866876kg and all30 authored limits within1.86e-7rad of the contract.

Actual Isaac forward-kinematics on the fixed100 samples/31 links passes against
original28-axis Pinocchio (ankle roll0): max position3.96e-7m, rotation4.53e-6rad.
This validates the importer axis alignment for that scope. No physics/PPO steps.
Its close phase is tracked separately and must not be confused with failed FK.
Full30-axis CPU Pinocchio/TBC MuJoCo sampling including ankle rolls also passes;
Isaac full30 is queued after the first process terminates. Representative clips,
full inertia/collision/servo dynamics and full Stage0 acceptance remain pending.
USD binary assets remain server-side until separately published with LFS payloads;
this code/evidence commit does not claim those payloads are uploaded.

## 2026-12-08 physical asset and actuator interface gates

Full30-axis100-pose Isaac FK passes and exits0 after lifecycle cleanup:
clear_instance unsubscribes the stop event before stop/app.close; no skip_cleanup.
A Python stack had located the old timeout in the stop callback's render loop.

All31 authored inertial tensors and COMs match URDF. Instance-proxy traversal
finds31 colliders and2 sole boxes. Eight sole corners relative to their own
rigid bodies match URDF within7e-9m(left)/3e-9m(right). The previous authored-world
comparison failed at78um on the right; it compared static authoring body poses
with URDF joint zero, not equivalent frames. Keep that failed evidence; no
collision geometry was changed to pass the local check. Actual runtime body FK
is separately verified.

Opt-in AssemblyServo runs on a real Isaac articulation.10ms command delay,
name-based stall torques, armature2e-4 and friction0.01/0.01/0.002 pass. Direct
PhysX getters confirm the values, not only actuator cfg. A separate5ms sensor
buffer matches actual physics samples with initial prehistory.20 physics ticks
remain finite and process exits0. This does not prove cross-engine response,
standing support forces, mirror dynamics or retargeted-motion acceptance.

Still pending: four actual retargeted clips/resources, cross-engine dynamics,
fixed-base one-step mirror, USD LFS payload publication and full completion audit.
0 PPO; no default robot/training entrypoint was changed.

## 2026-12-08 paired dynamics and initial-state correction

Actual fixed-base/no-gravity 30-axis pulse tests ran 15000 ticks per engine.
Original zero-boundary tests are preserved: maximum active-joint position
difference 0.022335 rad at shoulder roll on return to its unilateral limit.
MuJoCo default soft limit allows an overshoot; Isaac stops at the boundary.
An additional interior-state experiment preserves all physical parameters/limits
and reduces maximum difference to 0.003869 rad (right wrist). This diagnoses
limit interaction; it does not erase the boundary mismatch or prove exact dynamics.
Actual suspended one-step mirror test: 16 pairs/32 physics steps, maximum
position residual 1.722e-6 rad, velocity residual 0.001723 rad/s. Existing
geometric asymmetry remains; no exact mirror-dynamics claim.

The first floating-base standing comparison fell in Isaac because the script
configured default joint values without writing them to the physics state.
First-sample knee error was 0.871 rad. Original failure outputs are retained as
standing_*_unwritten_initial and standing_failure_diagnosis.json.
The corrected script explicitly writes base pose/velocity and joint state,
resets actuator history and asserts pre-step joint error below 1e-6 rad.
Actual 2000 x 1ms rerun exits 0 and remains standing. Tail foot Fz:
Isaac 8.86124295 N, MuJoCo 8.86115642 N, weight 8.86124230 N.
Final root heights 0.272633 and 0.271578 m respectively.
This is a two-second static-support result, not long-term or motion acceptance.

Remaining gates: native collision resources/four actual clips, complete CTest,
50Hz/grounding/motion FK and USD LFS publication. PPO steps remain zero.

Native full-target build exits0. CTest executes23 tests:19 pass,4 fail.
Three require missing collision meshes; ik_iterations_interfaces needs pinned
tools/runtime_sdk.py/run_selected.py not yet fetched. This is not full CTest pass.
See native_ctest_summary.json and native_ctest.log.

## 2026-12-08 resource recovery and remaining transport failure

Pinned tools (32 files with Git blob hashes) are restored, and the frozen profile
can resolve its original Collision_Detection path through a data-disk symlink.
Full CTest rerun now passes20/23; only self_collision_guard,
collision_linearization and certified_guard_stream fail on missing resources.
Raw binary and a compressed response recover445/447 collision meshes with
Git blob hash validation. Remaining pinned resources:
- models/Assembly_261110/meshes/head_Link_bounded05.stl (13359584 bytes)
- models/Assembly_261110/meshes/waist_Link_bounded05.stl (6659284 bytes)
Original raw reads truncated. Compressed JSON still failed for head; a range
probe proved raw download_url supports206 but actual ranged read later timed
out. Stop this repeating network path and report the blocker rather than
substitute meshes, turn off collision constraints or claim four clips passed.

Prepared pin_motion_fk.py, audit_motion_cpu_fk.py, export_motion_isaac_fk.py
and run_representative_gates.py, syntax-checked but NOT executed/validated.
The runner requires all447 exact Git blob hashes before invoking native cpp,
uses the frozen quality profile with guard off/QP avoidance on, and refuses
existing output folders to preserve failed runs.
50Hz export is explicitly fixed native solver base plus one initial sole-height
translation; it does not claim reconstruction of human global locomotion.
No original source angles, time, robot geometry or default training entrypoint
are changed. representative_source_manifest.json identifies four exact source
NPYs and their hashes. No PPO.

Actual all30 position/torque traces (both boundary and interior) and corrected
standing comparison are plotted below. The original failed standing trace is
also shown, with its initialization cause recorded above.

![Boundary positions](servo_steps30_joint_pos.png)
![Boundary motor torque](servo_steps30_motor_torque.png)
![Interior positions](servo_steps30_interior_joint_pos.png)
![Interior motor torque](servo_steps30_interior_motor_torque.png)
![Actual standing](standing_actual_comparison.png)
