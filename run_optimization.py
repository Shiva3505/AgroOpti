"""Run optimization comparison and save results."""
import sys, warnings
sys.path.insert(0, '.')
warnings.filterwarnings('ignore')
import json
from src.optimization.optimizer import run_comparison
from src.utils.config_loader import get_optimization_result_path

print('Running optimization comparison (3 algorithms x 3 runs)...')
comparison = run_comparison(crop_index=0, n_runs=3)

serializable = {}
for algo, stats in comparison.items():
    serializable[algo] = {
        'mean_J': stats['mean_J'], 'std_J': stats['std_J'],
        'best_J': stats['best_J'], 'mean_time': stats['mean_time'],
        'best_eval': stats['best_eval'], 'convergence': stats['convergence'],
    }

path = get_optimization_result_path('comparison_raw.json')
with open(path, 'w') as f:
    json.dump(serializable, f, indent=2)
print('Saved to:', path)

for algo, stats in comparison.items():
    ev = stats['best_eval']
    bJ = round(stats['best_J'], 3)
    yld = round(ev['predicted_yield'], 1)
    cst = round(ev['resource_cost'], 0)
    mt = round(stats['mean_time'], 2)
    print(f'{algo}: Best J={bJ}, Yield={yld} kg/ha, Cost=Rs{cst}, Time={mt}s')

print('Done.')
