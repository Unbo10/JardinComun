class PP:
    def __init__(self, collection_id: str, slot_id: str, original_width: int, original_height: int):
        self.collection_id = collection_id
        self.slot_id = slot_id
        self.original_width = original_width
        self.original_height = original_height

class Plant(PP):
    def __init__(self, figure_dict: dict, collection_id: str, slot_id: str):
        super().__init__(collection_id, slot_id, figure_dict['original_width'], figure_dict['original_height'])
        self.vertices: list[tuple] = [tuple(point_pair) for point_pair in figure_dict['value']['points']]
        self.abs_vertices: list[tuple] = [tuple([point_pair[0] / 100.0 * self.original_width, point_pair[1] / 100.0 * self.original_height]) for point_pair in figure_dict['value']['points']]

class Pot(PP):
    def __init__(self, figure_dict: dict, collection_id: str, slot_id: str):
        super().__init__(collection_id, slot_id, figure_dict['original_width'], figure_dict['original_height'])
        value: dict = figure_dict['value']
        self.x_center = value['x']
        self.x_center_rltv = value['x'] / 100.0 #*Relative (already a % in Label Studio)
        self.x_center_abs = self.x_center_rltv * self.original_width
        self.y_center = value['y']
        self.y_center_rltv = value['y'] / 100.0
        self.y_center_abs = self.y_center_rltv * self.original_height
        self.x_radius = value['radiusX']
        self.x_radius_abs = (value['radiusX'] / 100) * self.original_width
        self.y_radius = value['radiusY']
        self.y_radius_abs = (value['radiusY'] / 100) * self.original_height

class Point(PP):
    def __init__(self, figure_dict: dict, collection_id: str = None, slot_id: str = None):
        super().__init__(collection_id, slot_id, figure_dict['original_width'], figure_dict['original_height'])
        value: dict = figure_dict['value']
        self.x_rltv = value['x'] / 100
        self.x_abs = self.x_rltv * self.original_width
        self.y_rltv = value['y'] / 100
        self.y_abs = self.y_rltv * self.original_height