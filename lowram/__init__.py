"""Process-per-stage runtime for the Gradio app. Fork addition, see FORK_NOTES.md.

This package's jobs.py runs in the UI process and must never import torch or
hy3dgen; worker.py is the only module that loads models.
"""
