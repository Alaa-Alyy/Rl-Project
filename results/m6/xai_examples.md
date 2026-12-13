# Explainability Examples from Real DQN Decisions

Evaluated 600 decisions over 10 episodes using the mixed seed-zero Double DQN checkpoint.

## 1. First decision

Episode 1, step 1; executed action 2 (Hard practice on 'Addition Whole Numbers'); Progress Monitor forced revision: False.

![Top eight SHAP features for example 1](fig_shap_example_1.png)

### Q-head contributions

| Q head | Q-value |
| --- | ---: |
| mastery_gain | 1.747295 |
| challenge_fit | -0.174853 |
| time_cost | -0.216101 |

### Top five SHAP features

| Feature | Observation value | SHAP value |
| --- | ---: | ---: |
| session_step | 0.000000 | +0.553535 |
| recent_acc[Addition and Subtraction Integers] | 0.500000 | -0.225619 |
| recent_acc[Addition and Subtraction Positive Decimals] | 0.500000 | -0.213660 |
| recent_acc[Subtraction Whole Numbers] | 0.500000 | -0.194570 |
| retention[Addition and Subtraction Integers] | 0.000000 | -0.129120 |

### Counterfactual

If session_step changed from 0.000 to 0.129, the policy would select action 0 instead.

### Deletion result

| Result | Value |
| --- | --- |
| action_changed | False |
| features_ablated | 5 |
| original_q_value | 1.356342 |
| ablated_q_value | 1.547409 |

### Natural-language explanation

The executed learning activity is: Hard practice on 'Addition Whole Numbers'. The DQN value decomposition for the executed action is: mastery gain contributed +1.747 (positive); challenge fit contributed -0.175 (negative); time cost contributed -0.216 (negative). The strongest SHAP factors influencing this action value were: session_step (+0.554), recent_acc[Addition and Subtraction Integers] (-0.226), recent_acc[Addition and Subtraction Positive Decimals] (-0.214), recent_acc[Subtraction Whole Numbers] (-0.195), retention[Addition and Subtraction Integers] (-0.129). Counterfactual analysis: If session_step changed from 0.000 to 0.129, the policy would select action 0 instead. Deletion test: replacing 5 top SHAP feature(s) with their background means did not change the selected action. Counterfactual and deletion results describe model behavior under feature perturbations; they do not establish causal effects.

## 2. Forced revision

Episode 8, step 32; executed action 47 (Revision on 'Multiplication Fractions'); Progress Monitor forced revision: True.

![Top eight SHAP features for example 2](fig_shap_example_2.png)

### Q-head contributions

| Q head | Q-value |
| --- | ---: |
| mastery_gain | 2.852365 |
| challenge_fit | -0.151000 |
| time_cost | -0.195601 |

### Top five SHAP features

| Feature | Observation value | SHAP value |
| --- | ---: | ---: |
| retention[Ordering Fractions] | 0.986978 | +0.332594 |
| recent_acc[Ordering Fractions] | 0.973770 | +0.328304 |
| mastery_est[Addition and Subtraction Integers] | 0.678592 | +0.275320 |
| session_step | 0.516667 | -0.255258 |
| recent_acc[Addition Whole Numbers] | 0.545000 | +0.223936 |

### Counterfactual

If recent_acc[Addition Whole Numbers] changed from 0.545 to 0.500, the policy would select action 23 instead.

### Deletion result

| Result | Value |
| --- | --- |
| action_changed | True |
| features_ablated | 5 |
| original_q_value | 2.566376 |
| ablated_q_value | 1.883549 |

### Natural-language explanation

The executed learning activity is: Revision on 'Multiplication Fractions'. The progress monitor overrode the policy recommendation and forced a revision activity. The DQN value decomposition for the executed action is: mastery gain contributed +2.852 (positive); challenge fit contributed -0.151 (negative); time cost contributed -0.196 (negative). The strongest SHAP factors influencing this action value were: retention[Ordering Fractions] (+0.333), recent_acc[Ordering Fractions] (+0.328), mastery_est[Addition and Subtraction Integers] (+0.275), session_step (-0.255), recent_acc[Addition Whole Numbers] (+0.224). Counterfactual analysis: If recent_acc[Addition Whole Numbers] changed from 0.545 to 0.500, the policy would select action 23 instead. Deletion test: replacing 5 top SHAP feature(s) with their background means changed the selected action from 58 to 37. Progress monitor alerts: stagnation: estimated mastery gained < 0.005 over the last 5 steps; forgetting risk on topics Addition Whole Numbers, Addition and Subtraction Fractions. Counterfactual and deletion results describe model behavior under feature perturbations; they do not establish causal effects.

## 3. Contrasting decision

Episode 1, step 2; executed action 21 (Easy practice on 'Addition and Subtraction Positive Decimals'); Progress Monitor forced revision: False.

![Top eight SHAP features for example 3](fig_shap_example_3.png)

### Q-head contributions

| Q head | Q-value |
| --- | ---: |
| mastery_gain | 1.561397 |
| challenge_fit | -0.158594 |
| time_cost | -0.211076 |

### Top five SHAP features

| Feature | Observation value | SHAP value |
| --- | ---: | ---: |
| session_step | 0.016667 | +0.676500 |
| recent_acc[Addition and Subtraction Positive Decimals] | 0.500000 | -0.256224 |
| recent_acc[Addition and Subtraction Integers] | 0.500000 | -0.188078 |
| recent_acc[Subtraction Whole Numbers] | 0.500000 | -0.185083 |
| recent_acc[Addition and Subtraction Fractions] | 0.500000 | +0.111772 |

### Counterfactual

If session_step changed from 0.017 to 0.052, the policy would select action 11 instead.

### Deletion result

| Result | Value |
| --- | --- |
| action_changed | True |
| features_ablated | 5 |
| original_q_value | 1.191727 |
| ablated_q_value | 1.192019 |

### Natural-language explanation

The executed learning activity is: Easy practice on 'Addition and Subtraction Positive Decimals'. The DQN value decomposition for the executed action is: mastery gain contributed +1.561 (positive); challenge fit contributed -0.159 (negative); time cost contributed -0.211 (negative). The strongest SHAP factors influencing this action value were: session_step (+0.676), recent_acc[Addition and Subtraction Positive Decimals] (-0.256), recent_acc[Addition and Subtraction Integers] (-0.188), recent_acc[Subtraction Whole Numbers] (-0.185), recent_acc[Addition and Subtraction Fractions] (+0.112). Counterfactual analysis: If session_step changed from 0.017 to 0.052, the policy would select action 11 instead. Deletion test: replacing 5 top SHAP feature(s) with their background means changed the selected action from 21 to 1. Counterfactual and deletion results describe model behavior under feature perturbations; they do not establish causal effects.

## Aggregate results

Counterfactual found in **600/600 decisions (100.0%)**.
Deletion changed the action in **523/600 decisions (87.2%)**.
