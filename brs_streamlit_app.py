#The virtual env is  .venv313\Scripts\activate
#Run- Streamlit run brs_streamlit_app.py
import warnings
warnings.filterwarnings("ignore")

#Importing libraries
import math
import random
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from sklearn.model_selection import train_test_split
from sklearn import preprocessing
from scipy.sparse.linalg import svds

#Setting up streamlit page
st.set_page_config(
    page_title="Book Recommendation System",
    page_icon="✨",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.title("Book Recomendation System")
st.caption("Popularity Collaborative Filtering (Cosine/KNN/SVD)")

#Helpers
@st.cache_data(show_spinner=False)
def read_csv_safely(file_or_path):
  #read csv file uploaded or locla path
  if file_or_path is None:
    return None
  return pd.read_csv(file_or_path)

##Data Cleaning steps
#Finding unique val and return a new table(df)  with columns and count as column names
def unique_values(df):
  return pd.DataFrame({
      "Column":df.columns,
      "Count of unique values":[df[c].nunique(dropna=True) for c in df.columns]
 } )

#Findng missng val
def missing_values(df):
  val=df.isnull().sum()
  per=df.isnull().mean()*100
  return pd.concat([val,per],axis=1,keys=["missing values","percentage of missingvalues"])

#Replace values function

def replace_values(df, index, column1, column2, column3, column4):
    # Store the original value
    temp = df.loc[index, column1]

    # Allow mixed data types in columns being modified
    for col in [column1, column2, column4]:
        df[col] = df[col].astype(object)

    # Correct misplaced values
    df.loc[index, column1] = df.loc[index, column2]

    try:
        df.loc[index, column2] = str(
            df.loc[index, column3]
        ).split(";")[1]
    except (IndexError, AttributeError):
        pass

    df.loc[index, column4] = temp


#Building merged df
@st.cache_data(show_spinner=False) #This line will store the input instead of re-running the files again, this works if i\p is unchanged 
def build_merged_df(df_books,df_ratings,df_users):
  
  df_books.columns = df_books.columns.str.lower().str.replace("-", "_")
  df_ratings.columns = df_ratings.columns.str.lower().str.replace("-", "_")
  df_users.columns = df_users.columns.str.lower().str.replace("-", "_")
  
  #We used "ON" not "JOIN" to merge because,
  # on-> merges  based on columns, here isbn anduser-id are columms not index
  # join->merges based on index values, for that again we hav to onvert these isbn,user-id into index val
  merged_df=pd.merge(df_users,df_ratings,on="user_id")
  merged_df=pd.merge(merged_df,df_books,on="isbn")

  #Dropping Image columns
  for col in ["image_url_s","image_url_m","image_url_l"]:
    if col in merged_df.columns:
      merged_df.drop(col,axis=1,inplace=True)

  #Formatting the column names
  merged_df.columns=merged_df.columns.str.strip().str.lower().str.replace("-","_")

  #Creating location from country
  if "location" in merged_df.columns:
    merged_df["country"]=merged_df["location"].astype(str).apply(lambda x:x.split(",")[-1].strip())
    merged_df.drop("location",axis=1,inplace=True)
    merged_df['country'] =(
        merged_df['country']
        .replace("","other")
        .replace("n/a","other")
        .replace("n/a","other")
    )
  #Fix missing author/publisher
  if "publisher" in merged_df.columns:
    merged_df["publisher"]=merged_df["publisher"].fillna("Unknown")
  if "book_author" in merged_df.columns:
    merged_df["book_author"]=merged_df["book_author"].fillna("Unknown")

  #Fixing mismatched rows
  for idx in[906829,913994,946370,946371]:
    if idx in merged_df.index and "year_of_publication" in merged_df.columns:
      replace_values(merged_df,idx,"year_of_publication","book_author","book_title","publisher")

  #Converting yr of publi into int
  if "year_of_publication" in merged_df.columns:
    merged_df["year_of_publication"]=pd.to_numeric(merged_df["year_of_publication"],errors="coerce")
    merged_df["year_of_publication"]=merged_df["year_of_publication"].fillna(0).astype(int)

  #Handling outliers
  if "age" in merged_df.columns:
    merged_df["age"]=pd.to_numeric(merged_df["age"],errors="coerce")
    merged_df.loc[(merged_df["age"]>90) | (merged_df["age"]<10),"age"]=np.nan
    nulls=int(merged_df["age"].isnull().sum())
    if nulls>0:
      median=float(merged_df["age"].median(skipna=True))
      std=float(merged_df["age"].std(skipna=True))
      if np.isnan(median) or std==0:
        median=35.0
      if np.isnan(std) or std==0:
        std=10.0
      low=int(max(10,round(median-std)))
      high=int(min(90,round(median+std)))
      if low>=high:
        low,high=20,60
      random_age=np.random.randint(low,high+1,size=nulls)
      age_series=merged_df["age"].copy()
      age_series[pd.isnull(age_series)]=random_age
      merged_df["age"]=age_series.astype(int)
  return merged_df

#Popularity based recommender
@st.cache_data(show_spinner=False)
def build_popularity_df(merged_df,min_ratings=200):
  df=merged_df.copy()
  df["avg_ratings"]=df.groupby("book_title")["book_rating"].transform("mean")
  df["no_of_ratings"]=df.groupby("book_title")["book_rating"].transform("count")
  popular_df=df[["book_title","avg_ratings","no_of_ratings"]].drop_duplicates("book_title")
  popular_df=popular_df[popular_df["no_of_ratings"]>int(min_ratings)].sort_values(by="avg_ratings",ascending=False)
  return popular_df

#Cosine Similarity
@st.cache_data(show_spinner=True)
def build_cf_cosine_df(filtered_df,min_user_ratings=200,min_book_ratings=50):
  #filtered active users
  x=filtered_df.groupby("user_id").count()["book_rating"]>int(min_user_ratings)
  df=filtered_df[filtered_df["user_id"].isin(x[x].index)]
  #filter popular books
  y=df.groupby("book_title").count()["book_rating"]>=int(min_book_ratings)
  df=df[df["book_title"].isin(y[y].index)]
  pt=df.pivot_table(index="book_title",columns="user_id",values="book_rating").fillna(0)
  sim=cosine_similarity(pt)
  return df,pt,sim
def recommend_book_cosine(pt,similarity_scores,book_name,topn=5):
  if book_name not in pt.index:
    return None
  idx=int(np.where(pt.index==book_name)[0][0])
  similar=sorted(list(enumerate(similarity_scores[idx])),
  key=lambda x:x[1],reverse=True)[1:topn+1]
  recs=[(pt.index[i[0]], float(i[1])) for i in similar]
  return pd.DataFrame(recs,columns=[" Book","Similarity"])

#Building a knn model
@st.cache_data(show_spinner=False)
def build_knn_model(pt,n_neighbors=11):
  knn=NearestNeighbors(metric="cosine",algorithm="brute",n_neighbors=int(n_neighbors))
  knn.fit(pt)
  return knn
#Recommending books
def recommend_book_knn(knn,pt,book_name,n_values=11):
  if book_name not in pt.index:
    return None
  distances,indices=knn.kneighbors(pt.loc[book_name,:].values.reshape(1,-1),n_neighbors=int(n_values))
  dist=distances.flatten().tolist()
  idxs=indices.flatten().tolist()
  titles=[]
  dists=[]
  for i in range(1,len(idxs)):
    titles.append(pt.index[idxs[i]])
    dists.append(float(dist[i]))
  return pd.DataFrame({"Book":titles,"Distance":dists})

#Building SVD Model
@st.cache_data(show_spinner=True)
def build_svd_model(merged_df,min_interactions=50,k_factors=15,test_size=0.20,random_state=42):
  users_interactions_count_df=merged_df.groupby(["book_title","user_id"]).size().groupby("user_id").size()
  users_with_enough_df=users_interactions_count_df[users_interactions_count_df>=int(min_interactions)].reset_index()[["user_id"]]
  interactions_selected=merged_df.merge(users_with_enough_df,how="right",on="user_id")
  def smooth_user_preference(x):
    return math.log(1+x,2)
  interactions_full=interactions_selected.groupby(["book_title","user_id"])["book_rating"].sum().apply(smooth_user_preference).reset_index()
  if len(interactions_full)<10:
    return None
  le=preprocessing.LabelEncoder()
  le.fit(merged_df["book_title"].unique())

  train_df, test_df = train_test_split(
    interactions_full,
    test_size=float(test_size),
    stratify=interactions_full["user_id"],
    random_state=int(random_state)
)
  train_df=train_df.copy()
  test_df=test_df.copy()
  train_df["book_title"]=le.transform(train_df["book_title"])
  test_df["book_title"]=le.transform(test_df["book_title"])

  users_items_pivot_df=train_df.pivot(index="user_id",columns="book_title",values="book_rating").fillna(0)
  users_items=users_items_pivot_df.values
  users_ids=list(users_items_pivot_df.index)

  k=int(min(k_factors,min(users_items.shape)-1))
  if k<2:
    return None
  
  U,sigma,Vt=svds(users_items,k=k)
  sigma=np.diag(sigma)
  all_user_pred=np.dot(np.dot(U,sigma),Vt)
  preds_df=pd.DataFrame(all_user_pred,columns=users_items_pivot_df.columns,index=users_ids).transpose()
  return {"le":le,"pred_df":preds_df}

def recommend_svd_for_user(svd_obj,merged_df,user_id,topn=10):
  le=svd_obj["le"]
  preds_df=svd_obj["pred_df"]
  
  if user_id not in preds_df.columns:
    return None
  
  already=merged_df.loc[merged_df["user_id"]==user_id,"book_title"].dropna().astype(str).unique().tolist()
  user_preds=preds_df[user_id].sort_values(ascending=False).reset_index()
  user_preds.columns=["book_title_id","recStrength"]
  user_preds["book_title"]=le.inverse_transform(user_preds["book_title_id"].astype(int))
  recs=user_preds[~user_preds["book_title"].isin(already)].head(int(topn))
  return recs[["book_title","recStrength"]]

#Steamlit sidebar-Data Input
st.sidebar.header("Data Input")
st.sidebar.write("Upload Books.csv, Users.csv, Ratings.csv to proceed")

books_file = st.sidebar.file_uploader("Upload Books.csv", type=['csv'])
ratings_file = st.sidebar.file_uploader("Upload Ratings.csv", type=['csv'])
users_file = st.sidebar.file_uploader("Upload Users.csv", type=['csv'])


st.sidebar.divider()
use_local = st.sidebar.checkbox("Use Local CSVs from a folder (if not uploading)", value=False)
local_path = st.sidebar.text_input("Local folder path (optional)", value="")

def get_local_or_uploaded(uploaded, filename):
  #read csv file uploaded or locla path
  if uploaded is not None:
    return uploaded
  if use_local:
    folder = local_path.strip() if local_path.strip() else "."
    p = f"{folder}/{filename}"
    if os.path.exists(p):
      return p
  return None

books_src = get_local_or_uploaded(books_file, 'Books.csv')
ratings_src = get_local_or_uploaded(ratings_file, 'Ratings.csv')
users_src = get_local_or_uploaded(users_file, 'Users.csv')

# Initialize merged_df to None to ensure it's always defined
merged_df = None
if books_src is  None or ratings_src is  None or users_src is  None:
  st.info("Please upload **Books.csv**, **Ratings.csv**, and **Users.csv** to from the sidebar (or enable local loading).")
  st.stop()
else:
  df_books = read_csv_safely(books_src)
  df_ratings = read_csv_safely(ratings_src)
  df_users = read_csv_safely(users_src)

  df_books.columns = df_books.columns.str.lower()
  df_ratings.columns = df_ratings.columns.str.lower()
  df_users.columns = df_users.columns.str.lower()
  
  st.success("Files uploaded successfully")

  with st.spinner("Preparing merged dataset...."):
    merged_df = build_merged_df(df_books, df_ratings, df_users)

  # Ensure required columns exist
  required_cols = ['book_title', 'book_rating', 'user_id']
  missing = [c for c in required_cols if c not in merged_df.columns]
  if missing:
    st.error(f"Missing required columns after merge/cleanup: {(missing)}. Please check CSV column names")
    st.stop()

#Tabs
tab1,tab2,tab3,tab4=st.tabs(["Overview","EDA","Popularity","Recommend"])
with tab1:
  st.subheader("Dataset Overview")
  c1,c2,c3,c4=st.columns(4)
  c1.metric("Books rows",f"{len(df_books):,}")
  c2.metric("Ratings rows",f"{len(df_ratings):,}")
  c3.metric("Users rows",f"{len(df_users):,}")
  c4.metric("merged rows",f"{len(merged_df):,}")

  with st.expander("Show data samples"):
       st.write("Books(top 5)")
       st.dataframe(df_books.head())
       st.write("Ratings (top 5)")
       st.dataframe(df_ratings.head())
       st.write("Users (top 5)")
       st.dataframe(df_users.head())
       st.write("Merged (top 5)")
       st.dataframe(merged_df.head())

  with st.expander("Duplicates and missing values"):
      st.write("Duplicate")
      st.write({
          "Books duplicates" : int(df_books.duplicated().sum()),
          "Ratings duplicates" : int(df_ratings.duplicated().sum()),
          "Users duplicates" : int(df_users.duplicated().sum())
      })
      st.write("Missing values (merged)")
      st.write(missing_values(merged_df))

  with st.expander("Unique values (optional quick check)"):
        st.dataframe(unique_values(merged_df))

#With tab2
with tab2:
      st.header("Exploratory Data Analysis (EDA)")
      
      if "age" in merged_df.columns:
            st.subheader("**Age distribution**")
            df_users['age'] = pd.to_numeric(df_users['age'], errors='coerce')
            df_users = df_users[(df_users['age']>=5) & (df_users['age']<=90)]
            u = df_users['age'].value_counts().sort_index()
            fig = plt.figure()
            plt.bar(u.index, u.values)
            plt.xlabel("Age")
            plt.ylabel("Count of Users")
            plt.xlim(xmin=0)
            st.pyplot(fig, clear_figure=True)
      else:
            st.info("No age column found")
      
      if "year_of_publication" in merged_df.columns:
            st.markdown("**Year of publication distribution (yeaars > 1800)**")
            fig = plt.figure()
            y = merged_df[merged_df['year_of_publication'] > 1800]['year_of_publication']

            if len(y) > 0:
              sns.histplot(y, bins=50, kde=True)
              plt.xlabel("Year of Publication")
              plt.ylabel("Count of Books")
              st.pyplot(fig, clear_figure=True)
      else:
              st.info("year_of_publication column not found")
      
      st.markdown("**Ratings distribution**")
      fig = plt.figure()
      rating_counts = merged_df['book_rating'].value_counts().sort_index()
      sns.barplot(x=rating_counts.index, y=rating_counts.values)
      plt.xlabel('Rating')
      plt.ylabel('Number of ratings')
      st.pyplot(fig, clear_figure=True)
            
      st.markdown("**Top 10 countries**")
      fig=plt.figure()
      country_count=merged_df['country'].value_counts().head(10)
      plt.pie(country_count.values, labels=country_count.index, autopct='%1.1f%%', startangle=140)
      plt.axis('equal')
      st.pyplot(fig, clear_figure=True)

#With tab3              
with tab3:
  st.subheader("Popularity-based Recommender")
  if merged_df is None:
    st.warning("DataFrames are not loaded. Please ensure all required CSV files are uploaded or accessible locally in the sidebar.")
  else:
    min_r=st.slider("Minimum number of ratings per book (threshold)",200,1000,step=10)
    popular_df=build_popularity_df(merged_df,min_ratings=min_r)
    st.write(f"Books meeting threshold:**{len(popular_df):,}**")
    topn=st.slider("How many books to show",5, 100,20,step=5)
    st.dataframe(popular_df.head(int(topn)))

#With tab4
with tab4:
  st.subheader("Recommendation Engines")
  method=st.selectbox(
      "Choose a method",
      [
          "Collaborative (Cosine Similarity)",
          "Collaborative (KNN Iten-to-Item)",
          "Collaborative (SVD Matrix Factorization)",
         
      ]
  )
  if merged_df is None:
    st.warning("DataFrames are not loaded. Please ensure all required CSV files are uploaded or accessible locally in the sidebar.")
  else:
    filtered_df=merged_df.copy()

  #COSINE
  if method=="Collaborative (Cosine Similarity)":
      st.markdown("### Cosine Similariy (Memory-based CF)")
      min_user=st.slider("Min ratnigs per user (active users)",10,500,200,step=10)
      min_book=st.slider("Min ratings per book",5,200,50,step=5)
      with st.spinner("Building pivot table and similarity matrix...."):
        df_cf,pt,sim=build_cf_cosine_df(filtered_df,min_user_ratings=min_user,min_book_ratings=min_book)
        st.write(f"Pivot table size:**{pt.shape[0]:,}books x {pt.shape[1]:,}users**")
        book_name=st.selectbox("Pick a book title",options=pt.index.tolist()[:5000])
        topn=st.slider("Top-N recommendations",3,20,5)
        if st.button("Recommend (Cosine)",type="primary"):
          recs=recommend_book_cosine(pt,sim,book_name,topn=topn)
          if recs is None:
            st.warning("Book not found in pivot table.")
          else:
            st.dataframe(recs)

  #KNN
  elif method=="Collaborative (KNN Iten-to-Item)":
      st.markdown("### KNN (Item-to-Item)")
      min_user=st.slider("Min ratings per user (active users)",10,500,200,step=10)
      min_book=st.slider("Min ratings per book",5,200,50,step=5)
      n_neighbors=st.slider("neighbors to compute",5,30,11)
      with st.spinner("Preparing pivot table..."):
        df_cf,pt,sim=build_cf_cosine_df(filtered_df,min_user_ratings=min_user,min_book_ratings=min_book)
      with st.spinner("Training KNN model.."):
          knn=build_knn_model(pt,n_neighbors=n_neighbors)
      book_name=st.selectbox("Pick a book title",options=pt.index.tolist()[:5000])
      if st.button("Recommend [KNN]",type="primary"):
        recs=recommend_book_knn(knn,pt,book_name,n_values=n_neighbors)
        if recs is None:
          st.warning("Book not found in pivot table.")
        else:
          st.dataframe(recs)

  #SVD
  elif method=="Collaborative (SVD Matrix Factorization)":
      st.markdown("### SVD (Matrix Factorization(Model-based CF)")
      st.info("SVD can be heavier depending on dataset size.Use the button to run it on demand")

      min_interactions=st.slider("Min interactions per user",10,200,50,step=5)
      k_factors=st.slider("Number of latent factors (k)",2,50,15,step=1)
      topn=st.slider("Top-N recommendations",5,50,10,step=5)

      if st.button("Run SVD Training and predict",type="primary"):
        with st.spinner("Training SVD model and building prediction matrix..."):
          #svd_obj=build_svd_model(merged_df,min_interactions=min_interactions,k_factors=k_factors)
          
          st.session_state.svd_obj = build_svd_model(
            merged_df,
            min_interactions=min_interactions,
            k_factors=k_factors
        )
      if "svd_obj" in st.session_state and st.session_state.svd_obj is not None:
        svd_obj = st.session_state.svd_obj
        
        if svd_obj is None:
          st.error("Not enough data after filtering to build SVD model. Reduce thresholds or check dataset.")
        else:
          user_list=sorted(list(set(svd_obj["pred_df"].columns.tolist())))
          user_id=st.selectbox("select a user_id (from trained users",options=user_list)
          if st.button("Get recommendation for thsi user"):
            recs=recommend_svd_for_user(svd_obj,merged_df,user_id,topn=topn)
            if recs is None:
              st.warning("User not found in SVD prediction matrix.")
            else:
              st.dataframe(recs)
      st.divider()
      st.caption("Tip: If your dataset is very large increase thresholds (active users/popular books) to speed up similarity computations")