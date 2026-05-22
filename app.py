import joblib
import streamlit as st

pipe = joblib.load('predict_sentiment.pkl')

st.set_page_config(page_title='Анализатор тональности', page_icon="🎭")
st.title('🎭 Анализатор тональности текста')
st.markdown('Определяет, положительный или отрицательный отзыв')

user_input = st.text_area('📝 Введите ваш отзыв(English only):',height=150)

if st.button('"🔍 Определить тональность"'):
    if user_input.strip():
        prediction = pipe.predict([user_input])[0]
        proba = pipe.predict_proba([user_input])[0]

        conf = max(proba) * 100
        res = '😊 ПОЛОЖИТЕЛЬНОЕ' if prediction == 'positive' else '😡 ОТРИЦАТЕЛЬНОЕ'

        if prediction=='positive':
            st.success(f"{res} (Модель уверена на {conf:.1f}%")
        else:
            st.error(f"{res} (Модель уверена на {conf:.1f}%")
        st.progress(int(conf))
else:
    st.warning("⚠️ Введите текст!")


