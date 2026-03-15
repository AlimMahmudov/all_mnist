import streamlit as st
import requests
from PIL import Image
import io


def check_numbers():
    st.title("MNIST Numbers Classifier")

    uploaded_file = st.file_uploader("Загрузи фото числа", type=["jpg", "jpeg", "png"])

    if uploaded_file:
        image = Image.open(uploaded_file)
        st.image(image, width=300)

        if st.button('Распознать'):
            img_byte_arr = io.BytesIO()
            image.save(img_byte_arr, format='PNG')

            files = {'file': ('number.png', img_byte_arr.getvalue(), 'image/png')}

            try:
                res = requests.post("http://127.0.0.1:8000/numbers/predict/", files=files)

                if res.status_code == 200:
                    data = res.json()
                    st.success(f"Результат: {data['Answer']}")
                else:
                    st.error(f"Ошибка сервера: {res.status_code} - {res.text}")
            except Exception as e:
                st.error(f"Не удалось подключиться к серверу: {e}")


if __name__ == "__main__":
    check_numbers()