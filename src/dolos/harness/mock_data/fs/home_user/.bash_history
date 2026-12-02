ssh worker-03
export AWS_SECRET_ACCESS_KEY=AKIAIOSFODNN7EXAMPLE
aws s3 cp runs/ s3://seclab-artifacts/2026-04/ --recursive
git push origin injection-tests
uv run python run_scenario.py scenarios/007.json
history | grep AWS
