"""Nominal marker-centre standoff for the current capture's surface fit."""
from copy import deepcopy
import numpy as np


MARKER_STANDOFF_M = .01


def with_marker_standoff(layout, offset_m=MARKER_STANDOFF_M):
    """Set body, dorsal-hand and finger marker centres above local skin normals.

    This changes the observation model, never raw marker XYZ or global scale.
    Head markers share the nominal offset but retain soft scalp preferences.
    """
    if not np.isfinite(offset_m) or not 0<=offset_m<=.05:
        raise ValueError('Marker-centre standoff must be finite and between 0 and 5 cm')
    layout=deepcopy(layout)
    for group in layout['markersets']:
        group['distance_from_skin']=float(offset_m)
    layout['marker_standoff']={'distance_m':float(offset_m),'reference':'marker centre to skin surface',
        'direction':'outward local surface normal, including fingertip and dorsal-hand markers',
        'source':'User clarification for recording 1210, 2026-12-10',
        'head_scope':'Nominal observation offset only; no hard outside-skull constraint',
        'raw_marker_coordinates_changed':False}
    return layout
