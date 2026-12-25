from prepare import prepare
from evaluate import evaluate
from select import select
from validate import validate
from register_model import register_model

def run_pipeline():
    print("\nSTAGE 1: PREPARE")
    prepare()

    print("\nSTAGE 2: EVALUATE")
    evaluate()

    print("\nSTAGE 3: SELECT")
    selection = select()

    print("\nSTAGE 4: VALIDATE")
    is_valid = validate(selection)

    if not is_valid:
        print("\nPIPELINE BLOCKED: quality gate failed")
        return False

    print("\nSTAGE 5: REGISTRY")
    register_model(selection)

    print("\nPIPELINE PASSED")
    return True

if __name__ == "__main__":
    run_pipeline()