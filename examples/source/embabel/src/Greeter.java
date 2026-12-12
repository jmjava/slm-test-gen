@EmbabelComponent
public class Greeter {
    @Action
    public String greet(String name) {
        return "Hello, " + name;
    }
}
