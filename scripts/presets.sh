# Training presets (flags of `python -m blinkmimic.train`). With no flags, train.py is the SuperMimic baseline; every
# change is a flag, so all methods share simulator, MDP and evaluator.
declare -A PRESET=(
  # SuperMimic (paper hyperparameters, mjlab reimplementation)
  [supermimic]=""
  # InstantTrack (main configuration of InstantTrack v1.0, same code base)
  [instanttrack]="--pi_ema 0.995 --no_sync --fused_adam --fused_rot --compile_more --lr 4e-4 --wm_batches 5 --wm_hidden 1024,1024,1024 --fail_reset 0.3 --contact_reward 0.25"
  # this release: InstantTrack + structured world model, mirror augmentation, Muon on policy and world model,
  # reference-action skip, evaluation-guided reset allocation (--eprobe_*), policy batch 2048 with a 4x policy learning
  # rate decayed to 1x over 300 iterations (once the training return reaches 0.75, at iteration 1400 at the latest),
  # CUDA graphs for the updates, the collection step and the probe sweep; 3500 iterations, a policy checkpoint every 100
  # Sprout hand pose tracking (blinkmimic.hands, sprout_tests track-v9 task): the main recipe without the parts that
  # need motion clips or a G1 (mirror, reference-action skip, reference contacts, contact reward, probe sweeps)
  [hands]="--robot sprout --task hands --pi_ema 0.995 --no_sync --fused_adam --fused_rot --compile_more --lr 4e-4 --wm_batches 5 --wm_hidden 1024,1024,1024 --fail_reset 0.3 --wm_structured --pi_opt muon --wm_opt muon --wm_only_iters 0 --bin_fix --ckpt_minutes 0 --cuda_graph --graph_early --collect_graph --reset_masked --pi_batch 2048 --pi_lr_mult 4 --lr_decay_ret 0.75 --lr_decay_len 300 --iterations 3500 --ckpt_every 100 --ckpt_light --lr_decay_by 1400"
  # hands with pushes, delays and per-episode gains (robot sprout_dr): the eager collection path
  [hands_dr]="--robot sprout_dr --task hands --pi_ema 0.995 --no_sync --fused_adam --fused_rot --compile_more --lr 4e-4 --wm_batches 5 --wm_hidden 1024,1024,1024 --fail_reset 0.3 --wm_structured --pi_opt muon --wm_opt muon --wm_only_iters 0 --bin_fix --ckpt_minutes 0 --cuda_graph --graph_early --pi_batch 2048 --pi_lr_mult 4 --lr_decay_ret 0.75 --lr_decay_len 300 --iterations 3500 --ckpt_every 100 --ckpt_light --lr_decay_by 1400"
  # hands_full with finger target changes during episodes (robot sprout_full2)
  [hands_full2]="--robot sprout_full2 --task hands --pi_ema 0.995 --no_sync --fused_adam --fused_rot --compile_more --lr 4e-4 --wm_batches 5 --wm_hidden 1024,1024,1024 --fail_reset 0.3 --wm_structured --pi_opt muon --wm_opt muon --wm_only_iters 0 --bin_fix --ckpt_minutes 0 --cuda_graph --graph_early --pi_batch 2048 --pi_lr_mult 4 --lr_decay_ret 0.75 --lr_decay_len 300 --iterations 3500 --ckpt_every 100 --ckpt_light --lr_decay_by 1400"
  # hands_dr plus hand payloads and outside finger targets at episode starts (robot sprout_full)
  [hands_full]="--robot sprout_full --task hands --pi_ema 0.995 --no_sync --fused_adam --fused_rot --compile_more --lr 4e-4 --wm_batches 5 --wm_hidden 1024,1024,1024 --fail_reset 0.3 --wm_structured --pi_opt muon --wm_opt muon --wm_only_iters 0 --bin_fix --ckpt_minutes 0 --cuda_graph --graph_early --pi_batch 2048 --pi_lr_mult 4 --lr_decay_ret 0.75 --lr_decay_len 300 --iterations 3500 --ckpt_every 100 --ckpt_light --lr_decay_by 1400"
  [main]="--pi_ema 0.995 --no_sync --fused_adam --fused_rot --compile_more --lr 4e-4 --wm_batches 5 --wm_hidden 1024,1024,1024 --fail_reset 0.3 --contact_reward 0.25 --wm_structured --wm_mirror 0.5 --pi_opt muon --wm_opt muon --pi_ref_skip --wm_only_iters 0 --bin_fix --ref_contact_fix --ckpt_minutes 0 --cuda_graph --eprobe_share 0.15 --graph_early --collect_graph --reset_masked --pi_batch 2048 --pi_lr_mult 4 --lr_decay_ret 0.75 --lr_decay_len 300 --iterations 3500 --ckpt_every 100 --ckpt_light --eprobe_graph --eprobe_async 20 --eprobe_start 1000 --eprobe_every 125 --eprobe_decay 0.7 --lr_decay_by 1400"
)
