#!/bin/bash
# github_deploy.sh
# Automates Git initialization, committing, and tagging for the OSOD Benchmark

echo "Deploying OSOD Benchmark to GitHub..."

# 1. Initialize Git
git init

# 2. Add files
git add .

# 3. Commit
git commit -m "Initial release: OSOD Benchmark (Beyond Closed-Set Detection)"

# 4. Instructions for remote push
echo "Git repository initialized and committed locally."
echo ""
echo "To push to GitHub, run the following commands:"
echo "git branch -M main"
echo "git remote add origin https://github.com/your-username/osod-benchmark.git"
echo "git push -u origin main"
echo ""
echo "To create a release tag:"
echo "git tag -a v1.0.0 -m 'Release v1.0.0'"
echo "git push origin v1.0.0"
