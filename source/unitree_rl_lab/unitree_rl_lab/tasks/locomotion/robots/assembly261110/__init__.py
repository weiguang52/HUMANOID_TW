import gymnasium as gym
gym.register(id='Unitree-TW-Assembly261110-Velocity',entry_point=f'{__name__}.runtime:AssemblyEnv',disable_env_checker=True,kwargs={'env_cfg_entry_point':f'{__name__}.env_cfg:AssemblyEnvCfg','play_env_cfg_entry_point':f'{__name__}.env_cfg:AssemblyPlayCfg','rsl_rl_cfg_entry_point':f'{__name__}.rsl_rl_cfg:AssemblyRunnerCfg'})
