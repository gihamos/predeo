from pydantic import BaseModel,conint,Field
from typing import Annotated
from enum import Enum

class PropertyType(str, Enum):
    """
    Enum qui définit les types de propriétés valides sur Airbnb.
    """
    apartment = "Apartment"
    house = "House"
    condominium = "Condominium"
    loft = "Loft"
    townhouse = "Townhouse"
    bungalow = "Bungalow"
    villa = "Villa"

class RoomType(str, Enum):
    """
    Enum qui définit les types de chambres disponibles sur Airbnb.
    Les valeurs sont limitées pour garantir la cohérence des données.
    """
    entire_home = "Entire home/apt"
    private_room = "Private room"
    shared_room = "Shared room"
    hotel_room = "Hotel room"


class airbnbShema(BaseModel):
    """
    modele qui permet de predire le prix d'un logement en europe.

    Ce modèle permet de valider et de structurer les données liées à un logement.
    Il impose des contraintes sur certains champs (entiers non signés, valeurs limitées pour room_type).
    
    Champs :
    - neighbourhood_cleansed : Quartier ou zone géographique normalisée
    - property_type : Type de propriété (ex: Apartment, House, villa)
    - room_type : Type de chambre (Enum : Entire home/apt, Private room, Shared room, Hotel room)
    - accommodates : Nombre de personnes pouvant être hébergées (entier >= 0)
    - bathrooms : Nombre de salles de bain (entier >= 0)
    - bedrooms : Nombre de chambres (entier >= 0)
    - beds : Nombre de lits disponibles (entier >= 0)
    - latitude : Latitude géographique du logement
    - longitude : Longitude géographique du logement
    - review_scores_location : Score de localisation attribué par les utilisateurs
    """
    neighbourhood_cleansed: str
    property_type: PropertyType
    room_type: RoomType
    accommodates :Annotated[int,Field(ge=0,strict=True)]
    bathrooms: Annotated[int,Field(ge=0,strict=True)]
    bedrooms: Annotated[int,Field(ge=0,strict=True)]
    beds:Annotated[int,Field(ge=1,strict=True)]
    latitude: float
    longitude: float
    review_scores_location: float
    class Config:

        orm_mode = True
class PredictionResponse(BaseModel):
    status: int
    prix: float
    currency :str