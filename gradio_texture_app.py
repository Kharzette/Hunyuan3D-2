# Texture an existing mesh: gradio_app.py reduced to that one tab, on port 8081.
# Fork addition, see FORK_NOTES.md.

import sys

from gradio_app import main

if __name__ == '__main__':
    main(['--texture_only', '--port', '8081'] + sys.argv[1:])
