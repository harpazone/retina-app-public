from .gui import main

if __name__ == "__main__":          # guard: parallel export workers re-import this module
    raise SystemExit(main())
