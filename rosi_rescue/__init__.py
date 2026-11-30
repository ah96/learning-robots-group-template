"""rosi_rescue: your group's learned brain for ROSI (a TIAGo) in Flatland.

The package has two halves:

    rosi_rescue/learning/   everything about learning; runs without ROS (in the Dojo)
        encoder.py          what ROSI perceives:      raw observation dict -> network input   (you change this)
        reward.py           what ROSI wants:          the reward used in training              (you change this)
        training_env.py     glue: Dojo + encoder + reward -> an environment Stable-Baselines3 can train on
        policy.py           load a trained model together with the encoder it was trained with
        train.py            `ros2 run rosi_rescue train --config config/l1.yaml`
        evaluate.py         `ros2 run rosi_rescue evaluate --model ...`  (quick numbers and GIFs, Dojo only)

    rosi_rescue/ros/        ROSI in the Field (ROS 2)
        conversions.py      ROS messages -> the same raw observation dict the Dojo produces
        brain_node.py       the `rosi_brain` node: sensors in, velocity commands out, 10 Hz on sim time

The one rule that keeps the two halves consistent: the brain node rebuilds exactly
the observation dict the Dojo gives during training, then runs the *same* encoder
and network. If you change what the encoder reads, both halves follow automatically.
"""
