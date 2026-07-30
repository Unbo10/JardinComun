import json

from .labels import Plant, Point, Pot

def parse(file_names: list[str], terraces_idx: list[int]) -> list[dict]:
    parser: dict = {}
    for file_name, idx in zip(file_names, terraces_idx): #*(terrace_1.json, 1), (terrace_2.json, 2), ...
        with open(file_name, "r") as file:
            data = json.load(file)
        for date in data:
            # print(date['file_upload'])
            annots = date['annotations'][0]['result']
            # print(len(annots))
            objects: dict = {'plants': [], 'pots': [], 'points': []}
            i: int = 0
            while i < len(annots):
                annot: dict = annots[i]
                if annot['from_name'] == "pot_ellipse": #*assuming ellipse labels' name tag is such
                    next_name = annots[i + 1]['from_name'] if i + 1 < len(annots) else None
                    next2_name = annots[i + 2]['from_name'] if i + 2 < len(annots) else None
                    try:
                        if next_name == "bed_position":
                            if next2_name == "collection_id":
                                objects['pots'].append(Pot(annot, annots[i + 2]['value']['text'][0], annots[i + 1]['value']['text'][0]))
                                i += 3
                            else:
                                objects['pots'].append(Pot(annot, None, annots[i + 1]['value']['text'][0])) #*only bed_position (slot_id) available
                                i += 2
                        elif next_name == "collection_id":
                            if next2_name == "bed_position":
                                objects['pots'].append(Pot(annot, annots[i + 1]['value']['text'][0], annots[i + 2]['value']['text'][0]))
                                i += 3
                            else:
                                objects['pots'].append(Pot(annot, annots[i + 1]['value']['text'][0], None)) #*only collection_id available
                                i += 2
                        else:
                            objects['pots'].append(Pot(annot, None, None))
                            i += 1
                    except (IndexError, KeyError): #*in case there aren't ID labels
                        objects['pots'].append(Pot(annot, None, None))
                        i += 1

                elif annot['from_name'] == "plant_polygon": #*assuming polygon labels' name tag is such
                    next_name = annots[i + 1]['from_name'] if i + 1 < len(annots) else None
                    next2_name = annots[i + 2]['from_name'] if i + 2 < len(annots) else None
                    try:
                        if next_name == "bed_position":
                            if next2_name == "collection_id":
                                objects['plants'].append(Plant(annot, annots[i + 2]['value']['text'][0], annots[i + 1]['value']['text'][0]))
                                i += 3
                            else:
                                objects['plants'].append(Plant(annot, None, annots[i + 1]['value']['text'][0])) #*only bed_position (slot_id) available
                                i += 2
                        elif next_name == "collection_id":
                            if next2_name == "bed_position":
                                objects['plants'].append(Plant(annot, annots[i + 1]['value']['text'][0], annots[i + 2]['value']['text'][0]))
                                i += 3
                            else:
                                objects['plants'].append(Plant(annot, annots[i + 1]['value']['text'][0], None)) #*only collection_id available
                                i += 2
                        else:
                            objects['plants'].append(Plant(annot, None, None))
                            i += 1
                    except (IndexError, KeyError): #*in case there aren't ID labels
                        objects['plants'].append(Plant(annot, None, None))
                        i += 1

                elif annot['from_name'] == "reference_point":
                    next_name = annots[i + 1]['from_name'] if i + 1 < len(annots) else None
                    if next_name == "collection_id":
                        objects['points'].append(Point(annot, annots[i + 1]['value']['text'][0], None))
                        i += 2
                    else:
                        objects['points'].append(Point(annot, None, None))
                        i += 1

                else: #*safeguard against other labels
                    i += 1

            try:
                parser[f'ST-{idx}'][date['file_upload'].split("-", 1)[1]] = objects
            except KeyError:
                parser[f'ST-{idx}'] = {date['file_upload'].split("-", 1)[1]: objects}

    return parser