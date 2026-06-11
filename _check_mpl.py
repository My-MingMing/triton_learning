try:
    import matplotlib
    print("matplotlib OK:", matplotlib.__version__)
except ImportError:
    print("matplotlib MISSING")
