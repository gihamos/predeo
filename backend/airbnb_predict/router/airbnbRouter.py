from fastapi import APIRouter, status, HTTPException
import httpx
from shema import airbnbShema,PredictionResponse
from ml.airbnb_ai import load_and_predict

router = APIRouter(prefix="/predict", tags=["predict"])

async def fetch_rates():
    """Fonction utilitaire pour récupérer les taux de change."""
    async with httpx.AsyncClient() as client:
        response = await client.get("https://cdn.taux.live/api/latest.json")
        if response.status_code == status.HTTP_200_OK:
            return response.json()["rates"]
        else:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail="Impossible de récupérer les devises"
            )

@router.get("/currency", tags=["currency"], description="Liste des devises prises en charge")
async def getdevice():
    try:
        return await fetch_rates()
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))

@router.post("/airbnbPrix", status_code=status.HTTP_200_OK, description="Prédire le prix d'un appartement Airbnb",response_model=PredictionResponse)
async def getAirbnbprix(parm: airbnbShema, currency: str = "USD"):
    try:
        prix = load_and_predict(parm.model_dump())
        if currency.lower() == "usd":
            final_price = prix[0]
        else:
            rates = await fetch_rates()
            if currency.upper() not in rates:
                raise HTTPException(status_code=400, detail="Devise non supportée")
            final_price = prix[0] * rates[currency.upper()]

        return {
            "status": status.HTTP_200_OK,
            "prix": final_price,
            "currency": currency.upper()
        }
    except Exception as e:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))