# main.py

import time
from nn import NN
from utils import generate_dataset


prefix: str = "RNN-v2"
config_path: str = f"{prefix}/config.json"
data_path: str = f"{prefix}/data.json"
save_path: str = f"{prefix}/"


file = open(f"{prefix}/output.txt", 'w')
for _ in range(1):
    nn1 = NN(config_path=config_path, data_path=data_path, save_path=save_path)
    t1 = time.time()
    nn1.train()
    t2 = time.time()
    nn1.save()


    file.write(f"\nTraining Time: {t2-t1}\n")
    file.write(str(nn1.show_losses(loss_interval=10))+"\n")

    samples, actuals = generate_dataset(sample_size=2, seed=3)
    outs = [nn1.Trainer.forward(sample=sample) for sample in samples]

    for i in range(len(samples)):
        file.write(f"{samples[i]}  ->  {actuals[i]}  |  {outs[i]}\n")


file.close()