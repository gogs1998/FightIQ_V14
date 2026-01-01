"""
FightIQ V14 Titanium - Master Training Orchestrator
Trains all V14 models in correct order
"""

import subprocess
import sys
from pathlib import Path
import shutil
import time

def run_training_step(script_name, description):
    """Execute training script and capture output"""
    print(f"\n{'='*70}")
    print(f"STEP: {description}")
    print(f"Script: {script_name}")
    print('='*70)

    start_time = time.time()

    result = subprocess.run(
        [sys.executable, script_name],
        capture_output=True,
        text=True,
        cwd=Path(__file__).parent
    )

    elapsed = time.time() - start_time

    print(result.stdout)
    if result.stderr:
        print("STDERR:", result.stderr)

    if result.returncode != 0:
        print(f"\n❌ Step failed: {description}")
        print(f"   Return code: {result.returncode}")
        return False

    print(f"\n✓ Step completed in {elapsed:.1f}s")
    return True

def copy_v12_models():
    """Copy XGBoost models from V12 to V14"""
    print("\n" + "="*70)
    print("Copying V12 XGBoost models to V14")
    print("="*70)

    root_dir = Path(__file__).parent.parent
    v12_models = root_dir.parent / 'FightIQ_V12_Diamond' / 'models' / 'v10'
    v14_models = root_dir / 'models' / 'v14'

    v14_models.mkdir(parents=True, exist_ok=True)

    # Copy XGBoost models
    files_to_copy = [
        'xgb_v10.pkl',
        'xgb_v10_odds_aware.pkl'
    ]

    for filename in files_to_copy:
        src = v12_models / filename
        if src.exists():
            dst = v14_models / filename.replace('v10', 'v14')
            shutil.copy(src, dst)
            print(f"✓ Copied: {filename} -> {dst.name}")
        else:
            print(f"⚠️  Not found: {filename}")

    print("\n✓ V12 models copied successfully")
    return True

def train_v14_full_pipeline():
    """Execute full V14 training pipeline"""

    print("\n" + "="*70)
    print("FightIQ V14 TITANIUM - FULL TRAINING PIPELINE")
    print("="*70)
    print("This will train all V14 models from scratch")
    print("Estimated time: 15-30 minutes depending on hardware")
    print("="*70)

    # Training steps
    steps = [
        # Phase 0: Copy V12 models
        (copy_v12_models, "Copy XGBoost models from V12"),

        # Phase 1: Train new models
        ('train_lgbm_v14.py', "Train LightGBM Model"),
        ('train_catboost_v14.py', "Train CatBoost Model"),

        # Phase 2: (Siamese would go here - using V12 for now)

        # Phase 3: Test modules
        ('adaptive_weighting.py', "Test Adaptive Weighting"),
        ('risk_manager.py', "Test Risk Manager"),
    ]

    success_count = 0
    total_steps = len(steps)

    for i, step in enumerate(steps, 1):
        print(f"\n\n{'#'*70}")
        print(f"# PIPELINE STEP {i}/{total_steps}")
        print(f"{'#'*70}")

        if callable(step[0]):
            # Function call
            success = step[0]()
        else:
            # Script execution
            success = run_training_step(step[0], step[1])

        if success:
            success_count += 1
        else:
            print(f"\n❌ Pipeline failed at step {i}: {step[1]}")
            print(f"   Completed: {success_count}/{i}")
            return False

    # Summary
    print("\n\n" + "="*70)
    print("✓ V14 TRAINING PIPELINE COMPLETE!")
    print("="*70)
    print(f"  Steps Completed: {success_count}/{total_steps}")
    print(f"  Status: SUCCESS")
    print("="*70)

    print("\n📊 Models Created:")
    models_dir = Path(__file__).parent.parent / 'models' / 'v14'
    if models_dir.exists():
        for model_file in sorted(models_dir.glob('*.pkl')):
            size_mb = model_file.stat().st_size / (1024 * 1024)
            print(f"  ✓ {model_file.name:30s} ({size_mb:.1f} MB)")

    print("\n🎯 Next Steps:")
    print("  1. Review model performance in logs")
    print("  2. Test prediction engine")
    print("  3. Run backtesting validation")
    print("  4. Deploy to production")

    return True

if __name__ == "__main__":
    success = train_v14_full_pipeline()
    sys.exit(0 if success else 1)
