import os
import yaml

def load_parse_dict():
    with open(os.path.dirname(__file__)+'./conf.yaml', mode='r') as f:
        d = yaml.load(stream=f, Loader=yaml.FullLoader)

    return d


if __name__ == "__main__":
    arg = load_parse_dict()
    print(arg)