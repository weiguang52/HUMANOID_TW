from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlPpoActorCriticCfg,RslRlPpoAlgorithmCfg
from unitree_rl_lab.tasks.locomotion.agents.rsl_rl_ppo_cfg import BasePPORunnerCfg
@configclass
class AssemblyRunnerCfg(BasePPORunnerCfg):
 experiment_name='assembly261110_stage1'
 max_iterations=3000
 save_interval=100
 seed=42
 policy=RslRlPpoActorCriticCfg(init_noise_std=.2,actor_hidden_dims=[256,256,128],critic_hidden_dims=[256,256,128],activation='elu')
 algorithm=RslRlPpoAlgorithmCfg(value_loss_coef=1.,use_clipped_value_loss=True,clip_param=.2,entropy_coef=.002,num_learning_epochs=5,num_mini_batches=4,learning_rate=3e-4,schedule='adaptive',gamma=.99,lam=.95,desired_kl=.01,max_grad_norm=1.)
