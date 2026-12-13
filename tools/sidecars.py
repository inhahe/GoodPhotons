"""The names of the files ftrace writes beside an image `<stem>.<ext>`: the one list tools/ reads them by.

    from sidecars import AOV_NAMES, AOV_SUFFIXES, NOISY_GUIDES, TONE_NOTE   # tools/ is on sys.path

Standard library only, so that a script with no third-party package -- tools/clean_outputs.py, which every
build runs with whatever Python it finds -- can import it.
"""

# The guide and AOV images a render writes beside an image as `<stem>.<name>.pfm` (-oidn-write-guides,
# -write-aovs), in the order it writes them: main.cpp's kAovNames, which this list follows.
AOV_NAMES = ("albedo", "normal", "depth", "position", "prevposition", "motion", "motionfwd")
AOV_SUFFIXES = tuple(".%s.pfm" % n for n in AOV_NAMES)

# The marker beside guides that are not noise-free (main.cpp noisyGuidesMarker): `<stem>.guides-noisy.txt`.
NOISY_GUIDES = ".guides-noisy.txt"

# The note beside a -hdr PFM of how the image beside it was developed from it (main.cpp toneNotePath).
TONE_NOTE = ".tone.txt"
