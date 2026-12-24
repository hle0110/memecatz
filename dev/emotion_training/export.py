"""Step 3: the trained weights to final_dynamic.tflite, the file both apps use.

  python export.py final"""
import sys, numpy as np, os; os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"; import tensorflow as tf; from keras import layers as L; import keras
D=os.environ.get("EMOTION_DATA","emotion_data")+"/"; z=np.load(D+sys.argv[1]+".npz"); ch=tuple(z["__ch"]); depth=int(z["__depth"])
todo=[]
def conv(x,o,k,st,name):
    if k==3: x=L.ZeroPadding2D(1)(x)
    c=L.Conv2D(int(o),k,strides=st,use_bias=False); y=c(x); todo.append((c,[z[name+".weight"].transpose(2,3,1,0)])); return y
def bn(x,name):
    b=L.BatchNormalization(epsilon=1e-5); y=b(x); todo.append((b,[z[f"{name}.{k}"] for k in("weight","bias","running_mean","running_var")])); return y
def dense(x,o,name,act=None):
    d=L.Dense(int(o),activation=act); y=d(x); todo.append((d,[z[name+".weight"].T,z[name+".bias"]])); return y
inp=keras.Input((64,64,1),batch_size=1); x=L.ReLU()(bn(conv(inp,ch[0],3,1,"c"),"b")); i=ch[0]; n=0
for o in ch:
    for k in range(depth):
        st=2 if k==0 else 1; p=f"L.{n}"; y=L.ReLU()(bn(conv(x,o,3,st,p+".c1"),p+".b1")); y=bn(conv(y,o,3,1,p+".c2"),p+".b2")
        g=L.GlobalAveragePooling2D()(y); g=dense(dense(g,o//8,p+".f1","relu"),o,p+".f2","sigmoid"); y=L.Multiply()([y,L.Reshape((1,1,int(o)))(g)])
        s=bn(conv(x,o,1,st,p+".sk.0"),p+".sk.1") if st>1 or i!=o else x; x=L.ReLU()(L.Add()([y,s])); i=o; n+=1
out=dense(L.GlobalAveragePooling2D()(x),7,"f","softmax"); m=keras.Model(inp,out)
for l,w in todo: l.set_weights(w)
fn=tf.function(lambda x:m(x,training=False),input_signature=[tf.TensorSpec((1,64,64,1),tf.float32,name="face")]).get_concrete_function()
from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2 as freeze
fn=freeze(fn)
X=z["__x"]; ref=z["__p"]
for kind in("dynamic","float16"):
    c=tf.lite.TFLiteConverter.from_concrete_functions([fn]); c.optimizations=[tf.lite.Optimize.DEFAULT]
    if kind=="float16": c.target_spec.supported_types=[tf.float16]
    b=c.convert(); open(D+f"{sys.argv[1]}_{kind}.tflite","wb").write(b); it=tf.lite.Interpreter(model_content=b); it.allocate_tensors(); a,o=it.get_input_details()[0],it.get_output_details()[0]; R=[]
    for x in X: it.set_tensor(a["index"],x[None,:,:,None].astype("float32")); it.invoke(); R.append(it.get_tensor(o["index"])[0].copy())
    R=np.array(R); print(kind,len(b)//1024,"KB in",a["shape_signature"],sorted({q["op_name"] for q in it._get_ops_details()}),"out",o["shape"],"max difference from training code %.4f"%np.abs(R-ref).max(),"same answer %.3f"%(R.argmax(1)==ref.argmax(1)).mean())
