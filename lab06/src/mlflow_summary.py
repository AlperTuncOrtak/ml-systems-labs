"""Export every MLflow run of the lab06 experiment to one CSV."""
import mlflow

from common import LAB, RESULTS

if __name__ == "__main__":
    mlflow.set_tracking_uri((LAB / "mlruns").as_uri())
    runs = mlflow.search_runs(experiment_names=["lab06"], order_by=["start_time ASC"])
    keep = ["tags.mlflow.runName", "status", "params.train.batch_size", "params.train.accum_steps",
            "params.train.optimizer", "params.train.scheduler", "params.data.num_workers",
            "params.train.epochs", "metrics.val_acc", "metrics.test_acc",
            "metrics.samples_per_s", "metrics.peak_rss_mb", "run_id"]
    runs = runs[[c for c in keep if c in runs.columns]]
    runs.columns = [c.split(".", 1)[-1] if not c.startswith("tags") else "run_name"
                    for c in runs.columns]
    runs.to_csv(RESULTS / "mlflow_runs.csv", index=False)
    print(runs.to_string(index=False))
    print(f"\n{len(runs)} runs. Browse them with: mlflow ui --backend-store-uri lab06/mlruns")
