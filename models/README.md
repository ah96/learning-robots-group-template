# Submitted models

The Scrimmage and the Rescue Cup run exactly the models in this folder:

```
models/L1/best_model.zip   + models/L1/config.yaml
models/L2/best_model.zip   + models/L2/config.yaml
models/L3/best_model.zip   + models/L3/config.yaml
```

Copy them from your training runs, always both files together:

```bash
cp runs/l1_s1/best_model.zip runs/l1_s1/config.yaml models/L1/
```

The `config.yaml` must also be in `config/` as `final_L1.yaml` (`final_L2.yaml`, `final_L3.yaml`),
so that anyone can reproduce the model with `ros2 run rosi_rescue train --config config/final_L1.yaml`.
