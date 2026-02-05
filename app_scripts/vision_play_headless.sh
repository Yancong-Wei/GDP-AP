export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH=/home/aaa/yancow/app_gp:/home/aaa/yancow/app_gp/EconomicGrasp:/home/aaa/yancow/app_gp/source:$PYTHONPATH
/home/aaa/miniconda3/envs/mm-grasp/bin/python /home/aaa/yancow/app_gp/scripts/rsl_rl/play.py \
  --task AppGp-Vision-v0 \
  --num_envs 64 \
  --headless \
  --enable_cameras