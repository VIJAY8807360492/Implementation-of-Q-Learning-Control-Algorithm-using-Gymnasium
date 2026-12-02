# Implementation-of-Q-Learning-Control-Algorithm-using-Gymnasium

## Aim

To implement the **Q-Learning control algorithm** using the Gymnasium `FrozenLake-v1` environment and learn an optimal action-value function that enables the agent to select suitable actions for reaching the goal state while avoiding holes.

---

## Problem Statement
Design and implement a Q-learning control algorithm to train an agent in the FrozenLake environment so that it learns an optimal policy for reaching the goal while avoiding holes. The agent must interact with the environment, explore using an epsilon-greedy strategy, and update its Q-table through repeated episodes.


## Software Requirements
* Python 3.x
* Google Colab / Jupyter Notebook
* Gymnasium
* NumPy
* Matplotlib


## Environment Description
The experiment uses the FrozenLake-v1 environment from Gymnasium with a custom 4x4 grid layout defined by the map ["FFHF", "FSHF", "HFFF", "GFFH"].

F represents frozen surface,  
H represents holes,  
S is the start state,  
G is the goal state.  

## Theory

Q-Learning estimates the optimal action-value function directly.

The action-value function $Q(s,a)$ represents the expected return obtained when the agent takes action $a$ in state $s$, and then follows the best possible policy afterward.

The Q-Learning update rule is:

$$
Q(S_t,A_t) \leftarrow Q(S_t,A_t) + \alpha
\left[
R_{t+1} + \gamma \max_{a} Q(S_{t+1},a) - Q(S_t,A_t)
\right]
$$

Where:

| Symbol | Meaning |
|---|---|
| $S_t$ | Current state |
| $A_t$ | Current action |
| $R_{t+1}$ | Reward received after taking action $A_t$ |
| $S_{t+1}$ | Next state |
| $\alpha$ | Learning rate |
| $\gamma$ | Discount factor |
| $Q(s,a)$ | Action-value function |
| $max_{a} Q(S_{t+1},a)$ | Maximum action value in the next state |

---

## Epsilon-Greedy Action Selection

During training, the agent uses epsilon-greedy action selection.

With probability $\epsilon$, the agent explores by selecting a random action.

With probability $1-\epsilon$, the agent exploits by selecting the action with the highest Q-value.

$$
a =
\begin{cases}
\text{random action}, & \text{with probability } \epsilon \\
\arg\max_{a} Q(s,a), & \text{with probability } 1-\epsilon
\end{cases}
$$

---

## Algorithm
1. Initialize the FrozenLake environment and Q-table

2. Select actions using an epsilon-greedy policy.

3. Run episodes and update Q-values with the Q-learning formula.

4. Reduce epsilon after each episode.

5. Extract the final policy from the trained Q-table.


## Python Program

```python
# -------------------------------------------------
# Q-Learning Training
# -------------------------------------------------

episode_rewards = []

for episode in range(num_episodes):

    state, info = env.reset()

    action = epsilon_greedy_action(state, epsilon)

    total_reward = 0
    
    for step in range(max_steps_per_episode):
        
        next_state, reward, terminated, truncated, info = env.step(action)
        
        done = terminated or truncated
        
        total_reward += reward
        
        td_target = reward + gamma * np.max(Q[next_state])

        td_error = td_target - Q[state, action]

        Q[state, action] += alpha * td_error
        
        state = next_state

        if done:
            break

    episode_rewards.append(total_reward)

    epsilon = max(epsilon_min, epsilon * epsilon_decay)

```
---

## Output

### Final Q-table:
<img width="273" height="342" alt="image" src="https://github.com/user-attachments/assets/acf7bac8-6b6e-4876-b868-f57480545e99" />


### Estimated State-Value Function:
<img width="297" height="131" alt="image" src="https://github.com/user-attachments/assets/228b2ac8-d500-46f5-b73e-150a33005505" />


### Learned Policy:
<img width="186" height="112" alt="image" src="https://github.com/user-attachments/assets/86e0b410-5da9-4c1b-9e76-9d558425b4c6" />

### Average reward over last 1000 episodes: 
<img width="408" height="33" alt="image" src="https://github.com/user-attachments/assets/bbf3cca2-1b96-454b-9790-22facafcdcf7" />

### Graph
<img width="592" height="396" alt="image" src="https://github.com/user-attachments/assets/8dc6728b-4c98-41e2-bcb0-96c1ef6e4a74" />


---

## Result
Thus, the python program to implement the Q-Learning control algorithm using the Gymnasium FrozenLake-v1 environment and learn an optimal action-value function that enables the agent to select suitable actions for reaching the goal state while avoiding holes has been successfully.

---

## Inference
The Q-values indicate that some states have stronger action preferences, especially near the goal path. The average reward of 0.099 means the agent is able to reach the goal sometimes, but the performance is still modest because the environment is slippery and the exploration makes learning harder.

---
