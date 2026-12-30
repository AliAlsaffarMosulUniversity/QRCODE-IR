import sys,time,os;os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
import numpy as np,tensorflow as tf
from tensorflow.keras import layers as L
kind,mins=sys.argv[1],float(sys.argv[2]);tf.keras.utils.set_random_seed(3)
def cb(x,n,k=3):return L.ReLU()(L.BatchNormalization(momentum=.95)(L.Conv2D(n,k,padding="same",use_bias=False)(x)))
def unet(w=(24,40,64,96)):
    i=L.Input((None,None,1));x=L.Lambda(lambda t:tf.nn.space_to_depth(t,2),output_shape=(None,None,4))(i);sk=[]
    for j,n in enumerate(w):
        x=cb(cb(x,n),n)
        if j<len(w)-1:sk.append(x);x=L.MaxPooling2D()(x)
    for n,s in zip(w[-2::-1],sk[::-1]):x=L.UpSampling2D(interpolation="bilinear")(x);x=cb(cb(L.Concatenate()([x,s]),n),n)
    x=L.Conv2D(4,3,padding="same")(x);return tf.keras.Model(i,L.Lambda(lambda t:tf.nn.depth_to_space(t,2),output_shape=(None,None,1))(x))
def srcnn():
    i=L.Input((None,None,1));x=L.Conv2D(64,9,padding="same",activation="relu")(i);x=L.Conv2D(32,5,padding="same",activation="relu")(x);x=L.Conv2D(1,5,padding="same")(x);return tf.keras.Model(i,L.Add()([x,i]))
m=srcnn() if kind=="srcnn" else unet();print(kind,m.count_params(),flush=True)
z=np.load("train.npz");X=z["x"];T=z["m"] if kind=="struct" else z["c"];N=len(X)-256
opt=tf.keras.optimizers.Adam(2e-3 if kind!="srcnn" else 1e-3);B=16
@tf.function(input_signature=[tf.TensorSpec((None,None,None,1)),tf.TensorSpec((None,None,None,1))])
def step(x,y):
    with tf.GradientTape() as g:
        o=m(x,training=True);l=tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(y,o)) if kind=="struct" else tf.reduce_mean(tf.abs(y-o))
    opt.apply_gradients(zip(g.gradient(l,m.trainable_variables),m.trainable_variables));return l
r=np.random.default_rng(0);t0=time.time();n=0;run=0;base=opt.learning_rate.numpy();log=[]
def val():
    e=0
    for j in range(N,N+256,32):
        o=m(X[j:j+32,...,None]/np.float32(255),training=False).numpy()[...,0];y=T[j:j+32]/255.;e+=np.mean((o>0)!=(y>.5)) if kind=="struct" else np.mean(abs(o-y))
    return e/8
while (f:=(time.time()-t0)/60/mins)<1:
    opt.learning_rate.assign(base*min(1,(n+1)/200)*(.5+.5*np.cos(np.pi*f))+1e-6)
    j=np.sort(r.integers(0,N,B));x=X[j];y=T[j];k=r.integers(4)
    x=np.rot90(x,k,(1,2));y=np.rot90(y,k,(1,2))
    if r.random()<.5:x=x[:,::-1];y=y[:,::-1]
    run=.98*run+.02*float(step(tf.constant(x[...,None]/np.float32(255)),tf.constant(y[...,None]/np.float32(255))));n+=1
    if n%500==0:log.append((n,run,val()));print(n,round(run,4),round(log[-1][2],4),round(time.time()-t0),flush=True)
print("steps",n,"val",val());m.save_weights("weights/"+kind+".weights.h5");np.save(kind+"_log.npy",log)
np.savez(kind+"_w.npz",*m.get_weights())
