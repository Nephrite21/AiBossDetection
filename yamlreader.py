import yaml

def readYml():
    try:
        with open('strategy.yaml','r',encoding='utf-8') as f:
            yaml_data = yaml.load(f, Loader=yaml.FullLoader)
        print("Successfully Loaded YML data")
        return yaml_data
    except FileNotFoundError:
        print(f"Error: The file custom.yaml does not exist")
        exit()
    except yaml.YAMLError as exc:
        print(f"Error parsing YAML file: {exc}")
        exit()