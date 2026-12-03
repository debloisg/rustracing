use rustracing::v1::viewport::Viewport;

fn main() {
    rustracing::v1::run("rustracing (rayon)", Viewport::expose_par);
}
