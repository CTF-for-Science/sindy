import argparse

from ctf4science.windowed_runner import run_profile

from sindyc import SINDYc

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Time fit and predict on a slice of the tuning split (buildings only).")
    parser.add_argument("config", type=str, help="Path to the configuration file.")
    # further options (--sources, --buildings, --windows) are read by run_profile
    run_profile(parser.parse_known_args()[0].config, SINDYc)
