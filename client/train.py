# Deprecated entry point, kept so that `python -m client.train ...` keeps working: use `python -m client.main` (issue #6).
from client.main import main
if __name__ == "__main__":
    main()
