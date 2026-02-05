export PYTHONPATH=/home/aaa/yancow/app_gp:/home/aaa/yancow/app_gp/EconomicGrasp:/home/aaa/yancow/app_gp/source:$PYTHONPATH
/home/aaa/miniconda3/envs/mm-grasp/bin/python /home/aaa/yancow/app_gp/scripts/rsl_rl/train.py \
  --task AppGp-Vision-v0 \
  --num_envs 2048 \
  --device cuda:1 \
  --headless \
  --enable_cameras