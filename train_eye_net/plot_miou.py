import matplotlib.pyplot as plt
import numpy as np


baseline_acc = [0.9876]
baseline_energy = [1.0]
rowmask_acc = [0.9736, 0.9719, 0.9421]
rowmask_energy = [0.614, 0.609, 0.532]
regionmask_acc = [0.967, 0.9637, 0.9596]
regionmask_energy = [0.485, 0.481, 0.480]
edgaze_l_acc = [0.964]
edgaze_l_energy = [1.0]
edgaze_s_acc = [0.965]
edgaze_s_energy = [1.0]

fig, ax = plt.subplots(1, 1, figsize=(7, 4))

# ax.scatter(latency_evit, map_evit, c='navy', label='EViT', marker='*', s=250)
ax.scatter(baseline_energy, baseline_acc, c='green', label='Baseline', marker='s', s=200)
ax.scatter(edgaze_l_energy, edgaze_l_acc, c='maroon', label='Edgaze(L)+ROI', marker='o', s=200)
ax.scatter(edgaze_s_energy, edgaze_s_acc, c='cyan', label='Edgaze(S)+ROI', marker='o', s=200)
ax.scatter(rowmask_energy, rowmask_acc, c='blue', label='Ours (row)', marker='h', s=200)
ax.scatter(regionmask_energy, regionmask_acc, c='orange', label='Ours (region)', marker='^', s=200)

ax.set_xlabel('Normalized Front-end Energy', size=20)
ax.set_ylabel('mIoU', size=20)
ax.tick_params(axis='x', labelsize=18)
ax.tick_params(axis='y', labelsize=18)
# ax.set_title('CIFAR-100', size=20, y=1.3)
ax.grid(True, which='both', linestyle='--', linewidth=1.5)
ax.legend(loc='lower center', bbox_to_anchor=(0.7, 0.0),
          ncol=1, prop ={'size':16})

plt.tight_layout()
plt.savefig('plots/eye_tracking.png')