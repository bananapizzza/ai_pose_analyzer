# constants.py

POSE_MUSCLE_MAP = {
    'warrior2': {
        'primary_muscles': [
            "Deltoids (Shoulders)",
            "Quadriceps (Front Thigh)",
            "Gluteus Medius/Minimus (Outer Hip)"
        ]
    }
}

WARRIOR2_RULES = {
    'front_knee': {'min': 85, 'max': 115},
    'back_knee': {'min': 160, 'max': 180},
    'shoulders': {'min': 80, 'max': 110},
    'torso': {'max': 10}
}