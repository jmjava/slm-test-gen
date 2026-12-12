from typing import Annotated
from drivine import NodeFragment, NodeId


class Person(NodeFragment, labels=["Person"]):
    uuid: Annotated[str, NodeId()]
    name: str
