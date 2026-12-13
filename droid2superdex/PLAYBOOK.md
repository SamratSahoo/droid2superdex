# droid2superdex playbook: one DROID episode → a tuned SuperDex asset

You are running the pipeline for ONE episode (id given in the prompt) through the `droid2superdex` MCP tools.
Work autonomously to the end. Record every decision with `add_note`, and mark stages with `set_stage`.
Look at the images the tools produce (contact sheets, overlays) with the Read tool. Don't guess what's in a
frame.

## Hard rules
- **Physics must be real.**
  - No assists: no hidden attachments, no driven loads on the object, no contact filters, and no damping above
    about 2 /s, which would act as air drag.
  - The robot replays its recorded joints; the object moves only through contact.
- **Deformables must pass `validate_trial` on every frame.** That means zero self-intersection, zero cloth
  inside the robot, zero finger edges through the cloth and zero cloth below the support. Never report a
  config that fails.
- **Slurm:** trials are CPU jobs and never go to iliad-hgx-1 (`jobs.py` enforces this). Keep at most about 8
  jobs in flight.
- **Report honestly.** Give scores and what still differs. Don't overclaim.

## Stages
1. **fetch:** check `describe_episode` first: `recorded_task` (typed by the operator while recording) should agree with the `instructions` (DROID's later annotations, occasionally attached to the wrong episode). If they disagree, trust the frames and the recorded task, and say so in a note. Then run `fetch_episode`, then `wait_jobs`. Read `renders/sheet_ext1.jpg`, `sheet_ext2.jpg` and
   `sheet_wrist.jpg`. Decide:
   - **object class:**
     - `cloth_sheet`: towel, cloth;
     - `tshirt`: shirt, sweater;
     - `rigid_box`: block, box;
     - `drawer_cabinet`: drawer, cabinet.
   - **an object prompt for SAM 3,** e.g. 'yellow towel' or 'black t-shirt', specific enough to exclude
     look-alikes;
   - **a support prompt.**
2. **segment:** run `segment` (GPU job) and `robot_replay` in parallel, then `wait_jobs`.
3. **calibrate:** run `calibrate`.
   - It picks the exterior camera whose DROID extrinsics best match the robot silhouette.
   - If both cameras have robot IoU below about 0.6, rerun with `refine=true`.
   - It writes grasp anchors: the pad position and lowest fingertip z for each gripper close.
4. **support surface:**
   - **Height (z):** a pinched object rests below the lowest fingertip at its grasp. So the support top is
     roughly the lowest fingertip z minus the object's thickness (a few mm for cloth). Check this against the
     table mask.
   - **Round tables:** use `fit_round_table` at that z, and keep the fitted radius. Do not widen the table to get
     the object off the rim: if the real gripper pinches an edge that overhangs the rim, the sim must too (on a
     widened table the fingertips close above flat cloth and miss it). Round supports are built with a fine (2 mm)
     SDF; a coarse one rounds the edge by about a centimetre and shows up as "nodes below support" at the rim.
   - **Big rectangular tables:** use a `box` support of about 1.2 × 1.6 m centred under the object.
   - **Friction:** start at μ about 1.25, then set it from the slide probe (stage 10): real cloth on a table slides
     at about 0.3-0.7, which in this contact model needs a support μ near 0.05 with cloth μ 0.8. Change the
     support μ alone; keep the cloth μ.
5. **placement:** run `footprint` at the support z to get the object's extent and pose.
   - For cloth the grasp anchors must lie ON the object's edge as the real fingers do. Check
     `renders/sheet_wrist.jpg`.
   - Exterior-camera placement can be centimetres off. If the anchor is off the object, shift the object along
     its axis until the pad lands where the real fingers grab.
   - T-shirts can start pre-folded (`fold_lengthwise`), with a footprint half as wide as the shirt.
6. **build:** make the asset look and work like the real object, not a primitive stand-in.
   - **Rigid or articulated objects** (chargers, plugs, tools, containers, lids, drawers, anything with parts):
     type `object`. Call `asset_types` for the schema and the examples (wall_charger with folding prongs and a
     USB-A port, usb_a_plug, phone_connector), then compose parts with the real shapes (rounded_box, cylinder,
     capsule, extrude / lathe profiles, cuts for ports and recesses) and the real mechanisms (revolute hinges,
     prismatic sliders, ports + mates so a connector plugs in and pulls out by contact and friction).
   - **Sizes** from `footprint` and the wrist close-ups; **colours** from `sample_color` (whole object from its
     mask, or one part from a pixel), set as `color` on parts, cables and cloth.
   - **Features the video does not show** (e.g. prongs folded away) still belong on the asset if the object has
     them; say in a note which properties are measured, tuned or assumed from the object class.
   - Every build is loaded once by the tuner; unknown fields or constraint kinds fail the build, so fix the spec
     rather than work around it.
   - **Mechanisms move the real way.** Give each hinge or slider an `end_dir` (where the part points at the top of
     its range) from what the object does; the build sweeps every joint and fails if a part passes through another
     part or the table, and says whether the reversed axis is clear. Folding parts need the recess they fold into.
   - **Connections are physical.** A cable `attach` starts the cable where the cord leaves the part (`cable_exit`,
     or by default the back of a connector / the face toward the cable); trace the path to end next to the part.
   - **Gate before baseline:** `Read` every image in the build's `info.previews` (joints at start / middle / end,
     close-ups of every connection) next to the wrist frames. Check that each part moves the way the real one does
     and that every cable meets its plug with no gap. Note what you checked; fix and rebuild on any mismatch.
   Then `save_scene_spec` with the object's asset (or, when the episode handles several objects together,
   an `assets` list: each with a unique `name` and its own `pose`; tunables then read `<name>.<param>`, and the
   segment prompt should cover all of them, since scoring compares every asset against one object mask). Cables
   and cords are `cable` assets (a rod; `shape` coil / line / path, `radius`, `length`); a plug or charger brick is a
   `rigid_box` asset that the cable joins with `"attach": [{"end": "end", "to": "<brick name>"}]`. Tunables:
   `<cable>.bend` (EI, N m^2), `.linear_density`, `.mu`, `.damping`. Plus
   - **name:** `untuned`, a plausible but deliberately naive material (e.g. bending 100× too stiff);
   - **robot:** `{"mu_pad": 3.0, "grip_effort": 20}` (rubber pads). Scenes with a rigid part get a 0.2 mm finger contact
     band automatically, so the fingers do not sink into what they grip; override it with `robot.contact` (SuperDex
     ContactParams keys) only if a gripped part still fails `robot_in_object`. `grip_effort` rarely matters: in replay
     the gripper reaches its commanded closure;
   - **dt:** 0.001;
   - **contact:** cloth defaults (2 mm skin, self-contact on).

   Then save a second spec named `base` with the same geometry and a starting material:

   | parameter | value |
   | --- | --- |
   | membrane μ = λ | 120 N/m (knit fabric shears easily: 1500 behaves like paper and slides as a whole) |
   | bending | 1e-5 N·m |
   | density | 0.15 (shirts) to 0.5 (towels) kg/m² |
7. **baseline:** run `run_trial` for `base` and `untuned` (whole episode, `keep_rrd=true`). Open `overlay_image`
   at frames across the episode.
   - **First, does the grasp happen?** If the object never lifts, fix geometry before material:
     - placement along the grasp axis;
     - support z (fingertips must press the cloth: about 1–3 mm into its contact skin);
     - pad friction.
   - **If the whole sheet slides or turns instead of folding:** lower the membrane stiffness or raise the
     support friction.
   - **If the fold opens on release:** check whether a finger hooks the cloth (overlay around the release).
8. **tune:** use `sweep` over 2–3 tunables at a time on shortened trials (`duration_s` covering the phase that
   differs). Each round, take the best 1–2 and refine around them (×/÷3 for log parameters).
   - **Two objectives.** Climb `objective = IoU - 0.1 × realism penalty`, not IoU alone. The realism penalty is
     how far the material sits outside the real-fabric bands of the probes (stage 10), summed in band widths; 0
     means every probe is in band. `results` ranks trials this way: whole-episode runs first, then penetration-free,
     then probed, then by objective. Probes take minutes, a trial takes an hour, so probe a candidate material
     (`run_probes` with `values_json`) before replaying it, and skip materials far out of band.
   - Look at the phases too: untouched, each grasp, the gaps between grasps.
   - Stop when objective gains are below 0.01 or after about 4 rounds.
9. **validate:** run the best trial over the whole episode with `validate=true`.
   - If any frame fails, fix the physics, not the check: finer mesh (`res`), contact skin, support z or grip
     effort. Then re-run.
   - The untuned run must also pass, or be replaced by another clearly-wrong material that does.
10. **realism:** run `run_probes` on the best trial; it probes every asset. Cloth gets the textile bench (bending
    length, stretch, hang, drape, slide friction against real-fabric bands); other assets get category defaults
    (mass, mass per length, cable bending length, slide friction, joint hold and joint torque, connector
    pull-out force) with assumed ranges.
    - **Object-specific probes:** add what matters for this object to its asset spec as "probes", e.g.
      `{"kind": "joint_torque", "joint": "prong_l_joint", "band": [0.005, 0.05], "label": "fold a prong"}` or a
      `pull_out` band for its connector. Use the same kinds; give a band when you know the real range.
    - Realism is the mean penalty over the assets that have ranges.
    - The video constrains the material only weakly in places, so use the probes to resolve that.
    - Effective cloth friction in this contact model is about 1.7× the nominal pair value. Calibrate support friction
      from the slide probe, not from the numbers in the spec.
    - For parameters outside the band, test candidates with `run_probes` (`values_json`), then replay the best
      in-band candidate on the whole episode with `validate=true`.
    - The objective already trades the two: one band width outside costs 0.1 IoU. Report the IoU, the penalty and
      which probes are out of band for the final asset.
    - If an in-band material fails validation, find out why before rejecting it: a failure on frame 0 means the
      settle (initial geometry, layer gap, contact skin), not the material. Support friction is a scene value: change
      it alone (keep the cloth mu) when the slide probe is out of band.
11. **render:** run `render_videos` with the untuned and tuned trials (both need `sim.rrd`: run them with
    `keep_rrd=true` or `validate=true`).
    - Finish with `add_note`: the final scores, per-phase table, material values, scene changes, validation
      result, and what still differs.
    - `set_stage` render done.

## Known-good numbers (DROID FR3 + 2F-85)
- **Gripper mount:** 90° about link8 (DROID mount). Wrist ZED Mini fx is about 730 px.
- **Towel (AUTOLab):**
  - membrane μ = λ = 120;
  - bending 1e-5;
  - 0.5 kg/m²;
  - friction 0.8;
  - support μ 1.25;
  - pad μ 3.0;
  - 6 mm mesh;
  - 1 ms step;
  - occlusion-aware IoU 0.73, with zero penetration on 267 frames.
- **Drawer (GuptaLab):** coulomb and viscous joint friction and drawer mass dominate.
