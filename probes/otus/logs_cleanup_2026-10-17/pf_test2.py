def main(args):
    with open(args) as handle:
        tree = handle
        arrays = tree
        print(len(arrays))

        def to_events(prefix_info, layer):
            columns = prefix_info["columns"]
            pt = arrays[columns["pt"]]
            return pt

        out = to_events({}, "x")
        del arrays
    return out
