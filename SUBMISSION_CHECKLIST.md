# Submission checklist

- [ ] Upload all project files and folders to the GitHub repository.
- [ ] Run `pip install -r requirements.txt`.
- [ ] Run `python -m src.pipeline` and confirm both MLflow runs and model versions are created.
- [ ] Run `python -m src.flow` to demonstrate Prefect orchestration.
- [ ] Run `pytest -q` and confirm tests pass.
- [ ] Start API using `uvicorn src.api:app --reload`.
- [ ] Test `GET /health`.
- [ ] Test `POST /predict` with high-workload input.
- [ ] Test `POST /predict` with normal-workload input.
- [ ] Capture screenshots of dataset files, metrics, MLflow registered versions, Prefect flow, GitHub Actions passing run and API responses.
- [ ] Update REPORT.md with actual metric values and add screenshots/evidence.
- [ ] Submit the repository URL.
