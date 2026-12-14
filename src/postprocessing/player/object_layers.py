"""Select saved object poses for replay and comparison export."""


def mocap_cube_layer(arrays, *, tracking=True, contact=False, layout=True, smooth=False, filtered=None):
    """One layer-selection policy shared by interactive and exported comparisons."""
    if tracking and 'mocap_cube_tracking' in arrays:
        return arrays['mocap_cube_tracking'],'image-evidence cube tracking'
    key='mocap_cube_contact_'+('smoothed' if smooth else 'raw')
    if contact and key in arrays:
        return arrays[key],'legacy contact estimate'
    if layout and 'mocap_cube_layout' in arrays:
        from reconstruction.objects.initial_layout import seed_world_holds
        return seed_world_holds(arrays['mocap_cube'],arrays['mocap_cube_valid'],arrays['mocap_cube_layout'][0]),'initial seed + observation holds'
    source=filtered if smooth and filtered is not None else arrays
    return source['mocap_cube'],'cube observations and holds'
