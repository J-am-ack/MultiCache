import os

if os.environ.get("H3_OFFICIAL_CALIBRATION_CONFIG"):
    from official_video_hook import install
    install()
