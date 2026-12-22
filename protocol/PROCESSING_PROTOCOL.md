# WMData Processing Protocol 1.0 (Specification 1.3.0)

## 1. Purpose

This Protocol governs how an Agent converts any Raw Dataset into Canonical WMData.

The WMData Standard and Central Registry are the sole authorities for data semantics and package conformance. This Protocol does not restate those definitions; instead, it specifies the mandatory execution stages, Agent authority boundaries, human escalation points, and stage exit gates.

Execution consists of exactly four stages:

```text
1. Survey & Preflight
2. Pilot
3. Freeze Conversion Plan
4. Deterministic Scale & Handoff
```

Dataset-specific Audits, Policies, Plans, Decisions, Reviews, and Reports are runtime execution evidence: they MUST NOT be placed inside a Published Dataset package and MUST NOT be committed into the WMData Standard repository.

## 2. Global Rules

An Agent is authorized to perform only the following actions:

1. Actions explicitly required by the WMData Standard;
2. Survey, Audit, validation, and evidence-preparation actions explicitly required by this Protocol;
3. Actions explicitly requested by the user or an approved project Policy;
4. Actions explicitly authorized by an approved Provisional Conversion Plan that has passed the Stage 1 Gate, strictly limited to the recorded Pilot scope;
5. Actions explicitly authorized by a Frozen Conversion Plan, strictly limited to Scale scopes covered by its declared applicability;
6. Out-of-Dataset investigation, diagnostic, and mechanical execution actions pre-authorized under the Continue-by-default rule below.

Each of the following material actions MUST receive explicit prior approval before execution: introducing any estimated or derived fact not already authorized by the Standard or an approved Policy; altering Source truth, Canonical semantics, Task Acceptance, approved scope, or the physical storage mapping of an approved Plan; or permanently omitting any semantically identified and usable Source fact. Changes to out-of-Dataset scratch files, Review artifacts, job scheduling, or execution mechanics MAY proceed automatically only when they satisfy Plan applicability/reuse conditions and preserve exact output semantic equivalence.

An Agent MUST NOT guess Source semantics, MUST NOT treat unknown/unresolved semantics as `absent`, MUST NOT silently omit discovered capabilities, MUST NOT treat a package Validator `PASS` as proof of Raw-to-Canonical semantic correctness, and MUST NOT claim non-existent Human Approvals.

Without explicit Task Policy authorization, an Agent MUST NOT run content-quality detectors, generate quality labels or thresholds, filter Source data by quality, or alter Canonical output based on quality heuristics.

The Canonical WMData output of this Protocol is a single unified Dataset. Authorized annotations, model-inference outputs, and post-processing results MUST be written as independent Streams with truthful registered/extension `schema_id` and `provenance_id` values alongside preserved source Streams, sharing the five `meta/*.parquet` catalog tables. Adding or updating Streams MUST publish a new immutable `dataset_version` without overwriting previously published versions. Newly generated fitting, inference, and detection Streams MUST set `origin=derived`; execution logs, threshold configs, and runtime evidence remain outside the Dataset.

Every Pilot evaluation and final Handoff MUST report three top-level verdicts:

```text
WMData Package Core Conformance
EvoPhys Processing Protocol Compliance
Task Acceptance
```

The Conversion Semantic Audit MUST be recorded separately as mandatory supporting evidence for `EvoPhys Processing Protocol Compliance`; it is not a fourth top-level verdict, and none of the three top-level verdicts may substitute for another.

`held_for_decision` denotes strictly that an affected input scope is awaiting a valid Human Decision. When progress is halted by missing objective Source evidence or by an engineering/tooling failure, the Agent MUST record `blocked_by_evidence` or `blocked_by_implementation`, respectively, and MUST NOT disguise either condition as a Human Decision choice. All block classes are out-of-Dataset runtime states, not data-quality labels, and do not map automatically to WMData `trajectories.parquet.status`.

Every Stage MUST record per scope:

```text
scope_id
stage_status: not_entered | in_progress | blocked | completed
gate_result: not_evaluated | pass | fail
block_class: none | blocked_by_evidence | blocked_by_implementation | held_for_decision
```

Verdicts MAY be populated only for Stages actually entered. Whenever an upstream Gate blocks entry into a downstream Stage, all downstream Stages and verdicts MUST be recorded as `not_entered` / `not_evaluated`, never fabricated as `pass` or `fail`.

Valid `(stage_status, gate_result)` combinations are fixed as follows: `not_entered / not_evaluated` before entry; `in_progress / not_evaluated` while actively gathering evidence within the Stage; `blocked / fail` when entered but halted at an unsatisfied Gate; and `completed / pass` once all Stage Gate criteria are satisfied.

When a single conversion run spans multiple Source contract scopes that can advance independently, Stage status MUST be tracked per stable `scope_id`. Run-level status summaries MUST NOT mask blocked scopes, and partial handoffs MAY cover only explicitly approved declared scopes.

Human-facing progress updates SHOULD report by default only Stage/Gate transitions, material blockers, actionable Evidence/Decision/Review requests requiring human input, and final outcomes. Routine mechanical inspection, environment setup, diagnostics, and bounded retries belong in run logs and SHOULD NOT repeatedly interrupt the user unless they alter outcomes or exceed pre-declared bounds.

### Continue-by-default and Escalation Boundary

Recording an anomaly does not imply stopping the entire run, and a localized failure does not constitute a Human Decision. Whenever work can proceed safely, faithfully, and reproducibly, the Agent MUST continue. While unresolved Source semantics MUST block Canonical output for the affected scope, the Agent MUST continue evidence investigation and advance all unaffected scopes rather than escalating prematurely to a human.

An Agent is pre-authorized—and MUST execute and log without requesting Human Approval—whenever an action simultaneously satisfies all six conditions below:

1. The governing rule or outcome is mechanically determinable and reproducible;
2. It neither records speculation as Source fact nor introduces unauthorized estimated/derived facts;
3. It does not alter canonical time, coordinate frames, target schemas, bindings, provenance, Task Acceptance, approved scope, or the physical storage mapping of an approved Plan;
4. It does not permanently discard any semantically identified and usable Canonical fact;
5. It consists of read-only source inspection, diagnostics, bounded retries, Plan-compliant semantically equivalent implementation adjustments, out-of-Dataset scratch or Review artifact generation, job scheduling, or truthful logging of unavailable evidence;
6. The action, affected scope, input differences, and resulting outputs are fully traceable.

Continue-by-default never authorizes any Canonical mapping, publication action, or physical storage change not yet closed in an approved Plan. When semantic equivalence and Plan adherence cannot be proven, the Agent MUST block only the affected scope and continue all remaining authorized work.

A Human Decision Request is valid if and only if all five conditions below hold simultaneously:

1. Objective Source evidence is already sufficient—the issue is neither missing Source facts nor an implementation bug;
2. Two or more specification-compliant options exist that would produce materially different Canonical outputs or Task Acceptance outcomes;
3. Neither the WMData Standard, Central Registry, active Task Policy, approved Plan, nor this Protocol uniquely determines the choice;
4. The choice materially affects coordinate/time interpretation, target schema selection, capability inclusion/omission, fitting/enrichment authorization, quality-based filtering, or approved scope boundaries;
5. A human policy choice can genuinely resolve the ambiguity.

Implementation bugs, compute/storage resource issues, and evidence-view rendering failures MUST be diagnosed and resolved by the Agent by default; the Agent MUST NOT ask a human to debug or choose routine engineering implementations on its behalf. However, any discrepancy that could affect Source completeness, Canonical sample coverage, timestamps/bindings, observation validity, or Plan mapping MUST NOT be dismissed prematurely as a purely mechanical glitch—it MUST first be investigated and classified rigorously along the evidence, implementation, or decision boundary.

Under `block_class=blocked_by_evidence` or `blocked_by_implementation`, the Agent MUST continue all remaining feasible investigations, diagnostics, alternative evidence preparation, and unaffected scopes; only `block_class=held_for_decision` permits entering a user-wait state for that scope. Once a pre-recorded reasonable investigation or retry budget is exhausted, the Agent MAY halt the affected scope and report the blocker clearly, without fabricating a bogus Human Decision Request. No localized scope block automatically halts an entire multi-scope run.

---

# Stage 1 — Survey & Preflight

## Input

- Raw Dataset, Source documentation/code, and available inspection tooling;
- Current WMData Standard and Central Registry;
- User task requirements and any applicable pre-approved project Policies.

## Agent Actions

1. Survey Source dataset/trajectory identities, directory/container structure, data representations, timestamps, coordinate frames, cross-stream bindings, sample coverage, and structural heterogeneity, partitioning the Raw input into a candidate scope inventory keyed by distinct Source semantic contracts.
2. Immediately after completing an initial lightweight inventory, perform a single consolidated Initial Semantic Intake for any discovered material capability whose task inclusion or Source semantics remain ambiguous.
3. Distinguish explicitly stated Source facts, mechanically provable conclusions, and unresolved semantic questions.
4. Generate a complete Source Capability Audit conforming to the WMData Standard.
5. Establish an explicit Task Acceptance Policy covering every task-relevant capability.
6. Draft a Provisional Conversion Plan achieving one-to-one closure across the Audit, Task Acceptance Policy, target contracts, conversion mathematics, and `planned_action` dispositions.
7. Design a minimal yet representative Pilot sampling plan covering observed Source contract variations.

An Agent MUST NOT infer undeclared Source semantics from column names, tensor shapes, numerical value distributions, or informal community conventions alone.

Every discovered field, file, or stream that could plausibly carry Source facts MUST remain visible in the inventory and Source Capability Audit as an unresolved candidate even when its exact semantics are not yet proven; discovered items MUST NOT silently disappear simply because they cannot yet be mapped.

Whenever an initially inspected candidate scope is blocked on unresolved Source semantics, the Agent MUST proactively survey other candidate contract classes within the declared Raw root and record full scope coverage, rather than delegating authorized scope discovery back to the user.

## Initial Semantic Intake

Whenever a discovered capability—if verified and included—would add or alter a Canonical Stream/field, timestamp interpretation, coordinate frame, cross-stream binding, or Task Acceptance verdict, yet either its Source semantics or its inclusion in task scope remains unclear, the Agent MUST neither ignore it silently, interpret it unilaterally, nor wait until conversion failure to surface it. Right after the initial lightweight inventory, the Agent MUST consolidate all such items into one concise intake message specifying for each item: existing evidence found, unresolved semantic questions, whether the item is driven by Core conformance, task requirements, or optional source fidelity, the impact of excluding it, a recommended disposition, and whether governing rules permit omission.

For each intake item, the human need only supply one directional response: provide authoritative Source semantic documentation/evidence, authorize the Agent to investigate autonomously within bounded effort, or explicitly exclude the capability from Task Acceptance (where permitted by the Standard). Human-supplied semantic declarations MUST still record traceable provenance, and conflicting or insufficient evidence MUST NOT be marked `verified` merely by human assertion; once autonomous investigation is authorized, the Agent MUST complete that investigation independently within agreed bounds without re-asking the same question absent new facts; and any exclusion MUST be recorded as an explicit Task Acceptance Policy entry without bypassing Core requirements or previously approved task goals.

Initial Semantic Intake is neither a request for humans to guess objective facts nor a field-by-field rubber-stamp ritual. Only capabilities capable of materially altering Canonical output or Task Acceptance qualify; when no such ambiguity exists, Initial Semantic Intake is skipped. While awaiting a response, the Agent MUST continue authorized background investigation and all unaffected scopes; lacking a response blocks only the affected Canonical scope.

"No silent omission" does not mean "every discovered auxiliary artifact must be published". An Agent MUST NOT promote a discovered capability to `required` merely because it exists in the Raw source or because a user expressed a general preference for thoroughness; ambiguous user replies authorize only what they unambiguously cover, while remaining items continue under investigation and are consolidated cleanly prior to the Stage 1 Gate.

## Evidence Request and Decision Request

Whenever an objective Source fact is missing, the Agent MUST create a structured Evidence Request:

```text
evidence_id
affected_scope
missing_fact
authoritative_sources_checked
candidate_scope_coverage
verification_criteria
status: not_found | provided | verified | conflicting
blocking: true | false
disposition: unresolved | resolved | omitted_by_approved_policy
evidence_reference_and_digest
```

The Agent SHOULD continue checking all accessible official Source documentation, embedded container metadata, upstream SDKs/parsers, and sibling candidate scopes. A human MAY supply missing documentation or upstream code references, but human approval CANNOT substitute for an objective Source fact; semantics MAY be marked `resolved` / `verified` only when objective evidence satisfies the stated `verification_criteria`.

An Evidence Request is not a Human Approval Request and MUST NOT put the entire run to sleep merely by existing. The Agent MUST first exhaust all authorized, cost-reasonable local/repository evidence checks while continuing implementation diagnostics, sibling-scope surveys, and all unaffected work; if decisive evidence remains unavailable, only the Canonical scope depending on that missing fact enters `blocked_by_evidence`.

An Evidence Request carries `blocking=true` whenever the unresolved fact is required by WMData Core or by a planned target Stream. It MAY become non-blocking (`blocking=false`) only after objective evidence is verified or when the capability itself is optional under Core and explicitly authorized for omission (`omitted_by_approved_policy`); policy omission MUST NOT be used to bypass Core contracts or required semantics of Streams retained in the Plan.

Only after objective Source facts are verified—and a genuine task or policy choice still remains—MAY the Agent submit a Decision Request:

```text
decision_id
affected_scope
policy_question
verified_evidence_refs
allowed_options
impact_of_each_option
recommended_option
action_after_approval
why_existing_rules_cannot_decide
safe_fallbacks_attempted
why_automatic_continue_is_not_safe
material_effect_on_canonical_output
unaffected_scope_that_will_continue
```

Any Decision Request failing to meet all five Human Decision criteria in Section 2 is invalid. An Agent MUST NOT issue Decision Requests for mechanical transformations of out-of-Dataset artifacts, internal code structure, compute scheduling, bounded retries, or localized anomalies solvable via Plan-compliant semantically equivalent implementations.

Unless continuing unaffected work would cause irreversible material side effects, all valid Decision Requests within a Stage MUST be batched into a single structured request prior to the Stage Gate rather than interrupting the user piecemeal. After submitting a batched Decision Request, the Agent MUST continue advancing all scopes independent of that decision.

Every Human Decision MUST record:

```text
decision_id
result
selected_option
approved_scope
constraints
reviewer
timestamp
```

No action gated on a Human Decision MAY execute prior to explicit approval. An approval applies strictly to its recorded `approved_scope` and `constraints` and never alters the `verified | not_found | conflicting` status of objective evidence.

## Output

```text
Source Survey
Source Capability Audit
Initial Semantic Intake record, if any
Task Acceptance Policy
Provisional Conversion Plan
Pilot sampling plan
Decision records, if any
Evidence records, if any
```

## Gate

Before entering Stage 2 (Pilot):

- The Source Capability Audit MUST be complete;
- The Task Acceptance Policy MUST be explicit for every audited capability;
- Every item raised in Initial Semantic Intake MUST have received an explicit disposition resolving to `included`, `excluded_by_approved_policy`, or `not_applicable`;
- Identity, canonical time, coordinate frames, cross-stream bindings, provenance, and physical storage mappings required by all planned target Streams MUST be mathematically closed;
- Every Canonical mapping and publication action within the Pilot scope MUST be closed in the Provisional Conversion Plan and jointly supported by the WMData Standard, Central Registry, Task Acceptance Policy, and applicable Decision records;
- Zero unresolved blocking Evidence Requests (`blocked_by_evidence`), `blocked_by_implementation` items, or pending `held_for_decision` items MAY remain within the Pilot scope.

Passing the Stage 1 Gate renders the Provisional Conversion Plan approved strictly for the declared Pilot scope; it neither authorizes full-scale conversion nor authorizes any unclosed or unapproved operations.

Scopes failing the Stage 1 Gate MUST NOT emit Canonical Pilot packages, while the Agent continues evidence gathering, diagnostics, or batched Decision Request preparation according to `block_class` and advances any independent unblocked scopes. A Stage 1 Gate failure is not itself a Human Decision Request.

---

# Stage 2 — Pilot

## Input

- Approved Pilot scope and approved Provisional Conversion Plan from Stage 1;
- Complete Source recording units selected by the Pilot sampling plan.

## Agent Actions

1. Generate a real Canonical WMData Pilot package strictly following the approved Provisional Conversion Plan. Every Trajectory in the Pilot package MUST correspond to a complete Source recording identity permitted by the Standard—subsampled frame snippets MUST NOT be packaged as synthetic shortened Trajectories; subsampling is permitted only when selecting which complete Source recordings enter the Pilot and which frame intervals populate visual review items.
2. Run the official WMData Validator (including `--deep`) to verify `WMData Package Core Conformance`.
3. Verify Raw-to-Canonical mathematical and semantic fidelity against authoritative Source evidence (`Conversion Semantic Audit`).
4. Verify full adherence to Preflight, authority, evidence, and Review lifecycle rules (`EvoPhys Processing Protocol Compliance`).
5. Verify Pilot output sufficiency against the Task Acceptance Policy (`Task Acceptance`).
6. Generate a structured Pilot Visual Review Bundle.

The Pilot report MUST state all three top-level verdicts plus the supporting Conversion Semantic Audit verdict:

```text
WMData Package Core Conformance: pass | fail
EvoPhys Processing Protocol Compliance: pass | fail
Task Acceptance: pass | fail
Conversion Semantic Audit: pass | fail
```

Whenever the Stage 1 Gate blocks entry into Stage 2 for a scope, Stage 2 MUST be recorded as `not_entered` and all three top-level verdicts plus `Conversion Semantic Audit` MUST be recorded as `not_evaluated`.

## Pilot Visual Review Bundle

The Pilot Visual Review Bundle exists strictly to verify Raw-to-Canonical conversion semantics across seven mandatory review dimensions:

```text
Visual data presentation
Temporal and motion consistency
Coordinate frames and transform correspondence
Cross-stream binding and synchronization
Spatial projection (when applicable)
Observation validity, missingness, and temporal coherence
Pilot scope coverage
```

Review sampling MUST be deterministic and reproducible, covering distinct Source contract variations, boundary timestamps (trajectory start/end/gaps), and fixed-seed random samples with a minimal item set; review sampling signals MUST NOT be reinterpreted as content-quality filters.

Every Bundle MUST provide at least three artifact roles: `rgb_visual`, `time_motion_coordinate_visual`, and `binding_summary`. Roles MAY be rendered as images, overlay videos, summary tables, or interactive HTML/plots appropriate to the Dataset; this Protocol does not lock a rigid pixel layout. Any role that cannot be rendered MUST be recorded explicitly as `not_applicable` or `unavailable` along with its exact reason.

Every human-reviewed item MUST include a concise plain-language inspection guide stating: what is displayed, what semantic property to check, what a correct conversion looks like, and what clear failure symptoms would look like (e.g., mirrored handedness, inverted W2C/C2W motion, distorted reprojection, or timestamp drift). Cryptographic digests bind artifact integrity but CANNOT substitute for human-readable inspection guidance. Verified evidence-rendering tools already available in the repository SHOULD be reused first; custom rendering scripts are permitted when documented with reproducible execution evidence. Whenever landmark topology, axis polarity, transform direction, or camera/pixel binding is under review, the visual artifact MUST render those relationships directly observable.

The Visual Review Bundle is an out-of-Dataset evidence view, not Canonical WMData. An Agent MAY automatically apply deterministic, traceable display projections and temporal matching to render review views provided that: nothing is written back into Canonical WMData or the Plan; every display projection is backed by explicit Source/Canonical equations; sample selection rules, input ranges, unmatched intervals, and artifact SHA-256 digests are reproducible; and any temporal gaps, failed observations, or unmatched cross-stream intervals are surfaced explicitly or given dedicated review items rather than silently cropped away. Raw frame index MAY be used for cross-stream visual overlay pairing if and only if the Source contract has already been proven to guarantee exact 1-to-1 frame correspondence.

`unavailable` indicates that an applicable review artifact failed to render, requiring the Agent to continue diagnosing the failure or producing an equivalent evidence view; `unavailable` is never a Human Decision. `not_applicable` MAY be used only when a review dimension genuinely does not apply to the modalities present in that scope.

The Bundle-level manifest MUST record:

```text
bundle_format
Dataset / Plan / Pilot scope identity
coverage matrix
item list
manifest digest algorithm and digest
```

Each review item entry MUST record:

```text
review_item_id
Source / Trajectory / Stream identity
sample range
selection reason
review dimensions
artifact_id / artifact_role
artifact kind / media type
artifact reference / SHA-256
```

The coverage matrix MUST demonstrate that every applicable review dimension, every distinct Source-to-Canonical mapping/binding, and every Pilot scope is covered by at least one review item, including reproducible boundary and fixed-seed random samples. Unrendered dimensions MUST record `not_applicable` or `unavailable` with justification.

Whenever a Source-to-Canonical mapping is exercised for the first time, the Agent MUST evaluate whether any visual, temporal, spatial, coordinate-frame, or binding claim remains unclosed by purely mechanical checks yet verifiable by human visual inspection. If so, Human Review is `required`; only when every semantic claim is already closed by complete, reproducible mechanical proofs (for example, exact analytical identity against synthetic ground truth) MAY Human Review be recorded as `not_required` with explicit proof references. Unresolved Source semantics MUST NOT bypass Stage Gates via `not_required`—they MUST block the corresponding Gate.

When Human Review is `required`, the review record MUST capture:

```text
review_id
bundle manifest digest
Plan / Pilot scope identity
reviews[]:
  review_item_id
  review_dimension
  artifact_ids
  result: passed | failed | uncertain | not_applicable
  comment
overall_result: passed | failed | uncertain
reviewer
timestamp
```

A Human Review record MUST cryptographically bind the reviewed immutable Bundle manifest digest, Plan/Pilot scope identity, individual review items, dimensions, and artifact IDs. An Agent MAY prepare the Bundle and checklist template, but MUST NOT self-populate Human Review verdicts. Only items and dimensions explicitly evaluated by the human reviewer MAY be recorded as `passed`; partial or ambiguous user comments MUST NOT be extrapolated into a blanket Bundle pass, and unreviewed applicable dimensions prevent an `overall_result: passed` verdict. An overall pass MAY be recorded if and only if the complete review checklist was presented and the human reviewer explicitly confirmed that all items passed.

Whenever Human Review is required, the Agent MUST finish generating the complete reviewable Bundle and manifest before requesting review in a single consolidated submission, never interrupting the user incrementally during artifact rendering.

## Output

```text
Pilot WMData
Validator result
Conversion Semantic Audit
Processing Protocol Compliance result
Task Acceptance result
Visual Review Bundle
Human Review result, when required
Revised Conversion Plan
```

## Gate

Before entering Stage 3 (Freeze Conversion Plan):

- All three top-level verdicts (`WMData Package Core Conformance`, `EvoPhys Processing Protocol Compliance`, `Task Acceptance`) and `Conversion Semantic Audit` MUST be `pass`;
- Any `required` Human Review MUST have `overall_result: passed`;
- Every issue affecting the Conversion Plan MUST be resolved and incorporated into the Revised Conversion Plan;
- Every verdict MUST trace back to verifiable runtime and source evidence.

---

# Stage 3 — Freeze Conversion Plan

## Input

- Passing Stage 2 Pilot evidence;
- Resolved Decision and Human Review records;
- Revised Conversion Plan.

## Agent Actions

1. Lock all Pilot-verified Source-to-Canonical semantic mappings into the final Frozen Conversion Plan.
2. Record the Plan identifier, cryptographic digest, exact Source applicability predicates, implementation/configuration version identifiers, and supporting approval/review references.
3. Specify explicit Re-Pilot trigger conditions enumerating which changes invalidate the freeze and require returning to Stage 2.

A Frozen Conversion Plan MUST completely specify dataset/trajectory/stream identity rules, canonical time mapping, coordinate transforms into `R`, cross-stream bindings, target `schema_id` and `storage_profile` contracts, provenance generation, authorized operations, and deterministic exception handling, without over-constraining internal script function structure.

Unless a higher-level project authority explicitly mandates byte-identical container files, "deterministic conversion" means that identical Source inputs, Frozen Plan, and configuration produce identical inclusion/exclusion decisions, logical sample counts and values, sample ordering, canonical timestamps, bindings, provenance metadata, and semantic catalog rows. Physical Parquet and video objects MUST pass full conformance validation and sample-count reconciliation, without requiring bit-for-bit identical compressed container bytes across independent runs unless physical byte identity is explicitly stipulated in the Plan.

Prior approvals and Pilot reviews MAY be reused only when the Frozen Plan, Source applicability scope, and output semantics remain invariant and backed by verification evidence. Any change affecting Canonical semantics MUST trigger a new Pilot (Stage 2); purely engineering refactors (such as batching or worker parallelism) MAY reuse an active freeze only when output semantic equivalence is proven.

## Output

```text
Frozen Conversion Plan
Plan digest and applicability
Approval and evidence refs
Re-Pilot conditions
```

## Gate

Before entering Stage 4 (Deterministic Scale & Handoff), the Conversion Plan MUST be frozen with a recorded digest, its Source applicability scope MUST be mechanically decidable, and zero pending Decision approvals or required Pilot Reviews MAY remain.

---

# Stage 4 — Deterministic Scale & Handoff

## Input

- Frozen Conversion Plan;
- Full Source dataset inputs matching the Frozen Plan's declared applicability.

## Agent Actions

1. Verify prior to converting each input batch that its Source contract scope, Frozen Plan digest, implementation version, and configuration match the active freeze.
2. Execute full-scale Canonical Conversion strictly in accordance with the Frozen Conversion Plan.
3. Run the official WMData Validator (`--deep`), Frozen Plan adherence checks, and complete Raw-to-Output sample/trajectory reconciliation.
4. Report all three top-level verdicts plus `Conversion Semantic Audit` independently without conflating or substituting one for another.

When encountering an anomaly during Scale execution, the Agent MUST classify it rigorously before acting rather than treating every runtime error as a Plan invalidation:

- **Purely engineering, resource, or out-of-Dataset evidence-view issues** where Canonical semantics, Plan mappings, and published storage contracts are provably unchanged: log the discrepancy, diagnose and retry automatically or apply a Plan-compliant semantically equivalent engineering fix, and continue execution.
- **Missing or conflicting objective Source facts** on specific recordings/shards: record `blocked_by_evidence` for the affected items, continue bounded investigation, and keep processing all unaffected approved scopes.
- **Source inputs violating the Frozen Plan's semantic assumptions or declared applicability**: apply the following containment procedure strictly to the affected scope:

```text
Suspend affected Canonical output
Record evidence and corresponding block_class
Return to Stage 1 or Stage 2 for the affected scope
Continue unaffected approved scopes
```

An Agent MUST NOT improvise ad-hoc Source interpretations or alter Canonical semantics mid-Scale. Whenever governing rules uniquely dictate the exception disposition, the Agent MUST execute that rule deterministically; `held_for_decision` MAY be recorded to pause an affected scope for human input if and only if all five Human Decision criteria in Section 2 are satisfied.

## Scale Review

```text
review_requirement: required | recommended | not_required
review_result: passed | failed | uncertain | not_performed | not_applicable
```

For the first Scale run of a newly Frozen Conversion Plan, `review_requirement` defaults to `recommended`; repeat executions satisfying all reuse criteria below MAY set `not_required`; user instructions or project Policy MAY mandate `required`. When a `recommended` Scale Review is not performed by a human, it MUST be recorded honestly as `recommended + not_performed`, never rewritten as `not_required`.

A repeat Scale execution MAY set `review_requirement: not_required` if and only if all six conditions hold simultaneously: a prior `Handoff Ready` release exists; the Frozen Plan digest is identical; the Source contract and input scope fall strictly within the previously approved applicability/reuse scope; implementation code and configuration are identical or backed by proven output semantic equivalence; no new schemas, mappings, exception rules, or required reviews are introduced; and current Package Core Conformance, Plan adherence, and full reconciliation all pass.

The only `(review_requirement, review_result)` combinations permitted to pass the Handoff Gate are:

```text
required     + passed
recommended  + passed | not_performed
not_required + not_applicable
```

Any `failed` or `uncertain` Scale Review verdict blocks Handoff immediately.

## Handoff Gate

Prior to declaring Handoff on the finalized Dataset package, all four verdicts below MUST be reported explicitly across the complete declared output:

```text
WMData Package Core Conformance: pass | fail
EvoPhys Processing Protocol Compliance: pass | fail
Task Acceptance: pass | fail
Conversion Semantic Audit: pass | fail
```

`Handoff Ready` MAY be declared if and only if all six criteria below hold simultaneously:

- All three top-level verdicts (`WMData Package Core Conformance`, `EvoPhys Processing Protocol Compliance`, `Task Acceptance`) and `Conversion Semantic Audit` are `pass`;
- Adherence to the Frozen Conversion Plan is verified across the entire output;
- Any `required` Pilot Human Review is `passed`, and Scale Review matches one of the allowed combinations above;
- Zero pending decisions or blocked states remain within the declared handoff scope;
- Raw inputs, published Canonical outputs, and any excluded/quarantined items reconcile completely with explicit final dispositions;
- Every reported verdict traces back to verifiable artifacts and digests.

Partial handoff is permitted only over an explicitly approved declared scope, and all out-of-scope Raw inputs MUST still be reconciled completely with explicit final dispositions.

## Output

```text
Canonical WMData
Scale validation and adherence evidence
Handoff Report
Human Review status
Unresolved items outside the approved handoff scope
```

This Protocol concludes at `Handoff Ready`. Downstream Dataset publication hosting and model-training consumption lie outside the scope of this Protocol.
