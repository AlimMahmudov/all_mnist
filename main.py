from fastapi import FastAPI
import uvicorn
from mysite.api.cifar10 import cifar10_router
from mysite.api.cifar100 import cifar100_router
from mysite.api.fashion import fashion_router
from mysite.api.numbers import numbers_router


app = FastAPI(title="All Models API")


app.include_router(cifar10_router)
app.include_router(cifar100_router)
app.include_router(fashion_router)
app.include_router(numbers_router)


if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8000)