# gp9pairs — grasp-outcome pair generation inputs (paper Figs. 5/7)

Near-identical hand trajectories with opposite grasp outcomes for four YCB
objects (005 tomato soup can / 007 tuna fish can / 009 gelatin box / 011
banana; pairs defined in `pairs_sel.json` as `<object>: [base_case,
perturbed_case]` where the perturbation `_d0_Xmm` displaces initial fingertip
clearance). For each of the 8 cases this directory bundles:

- `conditions/<case>/<cam>/mesh_color_w{0,1}.mp4` — PASC control renders
  (master camera 840412060917, windows from `window_plan.json`),
- `videos/<case>/<cam>/video_w0.mp4` — the real 49-frame DexYCB seed video,
- `outputs/<obj>_pair_ours.mp4` — our model's generated success/failure pair
  videos (CONTROL | OURS columns), assembled by `make_pair_videos.py` from
  `eval_res/gt52pairs9_corr_chain/<case>/…` generations
  (`gen_corr_chain.sh` drives `appearance_gen/utils/run_sim_ff10_chains.py`),
- `render_conditions.sh` — the condition rendering entry.

The 3D success/failure rollouts themselves (trajectories + meshes) come from
the released `grasp_pairs9` sim package (`data/grasp_pairs_x/grasp_pairs9`);
the software-rasterized 3D pair overview videos/posters for all nine objects
are in `../grasp_pairs/` (repository root).
