"""Network M: one encoder-decoder, two outputs (grey image and module map), trained on trajectory blur and general degradations."""
import sys,time,os;os.environ["TF_CPP_MIN_LOG_LEVEL"]="3"
import numpy as np,tensorflow as tf
from tensorflow.keras import layers as L
W=(32,48,80,128,160)
def cb(x,n,k=3):return L.ReLU()(L.BatchNormalization(momentum=.95)(L.Conv2D(n,k,padding="same",use_bias=False)(x)))
def netm(w=W):
    i=L.Input((None,None,1));x=L.Lambda(lambda t:tf.nn.space_to_depth(t,2),output_shape=(None,None,4))(i);sk=[]
    for j,n in enumerate(w):
        x=cb(cb(x,n),n)
        if j<len(w)-1:sk.append(x);x=L.MaxPooling2D()(x)
    for n,s in zip(w[-2::-1],sk[::-1]):x=L.UpSampling2D(interpolation="bilinear")(x);x=cb(cb(L.Concatenate()([x,s]),n),n)
    x=L.Conv2D(8,3,padding="same")(x);return tf.keras.Model(i,L.Lambda(lambda t:tf.nn.depth_to_space(t,2),output_shape=(None,None,2))(x))
if __name__=="__main__":
    mins=float(sys.argv[1]);tf.keras.utils.set_random_seed(3);m=netm();print("params",m.count_params(),flush=True)
    Z=np.load("train2.npy",mmap_mode="r");N=len(Z)-240;B=12;opt=tf.keras.optimizers.Adam(1.5e-3);S1=tf.TensorSpec((None,None,None,1))
    def loss(o,m_,c):return tf.reduce_mean(tf.nn.sigmoid_cross_entropy_with_logits(m_,o[...,1:]))+tf.reduce_mean(tf.abs(c-o[...,:1]))
    @tf.function(input_signature=[S1,S1,S1])
    def step(x,a,c):
        with tf.GradientTape() as g:l=loss(m(x,training=True),a,c)
        G,_=tf.clip_by_global_norm(g.gradient(l,m.trainable_variables),1.);opt.apply_gradients(zip(G,m.trainable_variables));return l
    r=np.random.default_rng(0);t0=time.time();n=0;run=0;lg=[]
    def prep(z):z=z.astype(np.float32)/255;return [tf.constant(np.ascontiguousarray(z[:,i,...,None])) for i in range(3)]
    def val():
        e=[]
        for j in range(N,N+240,24):x,a,c=prep(Z[j:j+24]);e.append(np.mean((m(x,training=False).numpy()[...,1:]>0)!=(a.numpy()>.5)))
        return float(np.mean(e))
    while (f:=(time.time()-t0)/60/mins)<1:
        opt.learning_rate.assign(1.5e-3*min(1,(n+1)/300)*(.5+.5*np.cos(np.pi*f))+1e-6)
        z=Z[np.sort(r.integers(0,N,B))];z=np.rot90(z,r.integers(4),(2,3))
        if r.random()<.5:z=z[...,::-1]
        run=.99*run+.01*float(step(*prep(z)));n+=1
        if n%500==0:lg.append((n,run,val()));print(n,round(run,4),"module error",round(lg[-1][2],4),round(time.time()-t0),flush=True);m.save_weights("weights/motion.weights.h5")
    print("steps",n,"val",val());m.save_weights("weights/motion.weights.h5");np.save("motion_log.npy",lg)
