import os,sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from router import airbnbRouter

srv=FastAPI(title="Api de prediction de prix de Airbnb",description="cette api permet de predire le prix des logement en europe suivant certain critère")
origins=["*"]
srv.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
srv.include_router(airbnbRouter.router)
@srv.get("/")
def root():
    return {"message":"API Prete"}

