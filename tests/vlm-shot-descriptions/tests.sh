#!/bin/bash

set -euxo pipefail

# The README is an overview with no code cells; the 00-03 notebooks run on a GPU workspace.
cd /home/ray/default/templates/vlm-shot-descriptions

python /home/ray/default/tests/vlm-shot-descriptions/nb2py.py \
    README.ipynb README.py

python README.py
rm README.py
